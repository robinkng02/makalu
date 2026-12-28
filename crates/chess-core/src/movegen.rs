//! Fully legal move generation.
//!
//! Legality is decided during generation, without make/test/unmake:
//! - king moves are checked against attacks with the king removed from the board,
//! - double check allows king moves only,
//! - single check restricts targets to "capture the checker or block",
//! - pinned pieces may only move along the pin line,
//! - en passant is verified explicitly (it removes two pieces from a rank),
//! - castling checks the king path with king and rook lifted (Chess960-safe).
//!
//! Moves are split into *noisy* (captures, queen promotions) and *quiet*
//! (everything else, including under-promotions) so search can generate
//! them in stages.

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::moves::{Move, MoveList, flag};
use crate::position::Position;
use crate::types::{CastleSide, Color, PieceType, Square};

/// All legal moves.
pub fn generate_all(pos: &Position, list: &mut MoveList) {
    generate::<true, true>(pos, list);
}

/// Legal captures (including en passant) and queen promotions.
pub fn generate_noisy(pos: &Position, list: &mut MoveList) {
    generate::<true, false>(pos, list);
}

/// Legal non-captures, castling and under-promotions.
pub fn generate_quiet(pos: &Position, list: &mut MoveList) {
    generate::<false, true>(pos, list);
}

/// Convenience wrapper returning all legal moves.
pub fn legal_moves(pos: &Position) -> MoveList {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    list
}

/// Whether `mv`, which may be any bit pattern, is a legal move. Much cheaper
/// than generating all moves, except for castling and en passant.
pub fn is_legal(pos: &Position, mv: Move) -> bool {
    let us = pos.side_to_move();
    let (from, to) = (mv.from(), mv.to());
    let own = pos.color(us);
    if !own.contains(from) || pos.checkers().more_than_one() && from != pos.king_square(us) {
        return false;
    }
    if mv.is_castle() || mv.is_en_passant() {
        return legal_moves(pos).contains(&mv);
    }
    // Two of the flag patterns stand for nothing.
    if !mv.is_promotion() && !matches!(mv.flags(), flag::QUIET | flag::DOUBLE_PUSH | flag::CAPTURE)
    {
        return false;
    }
    let enemy = pos.color(!us);
    let occupied = own | enemy;
    if own.contains(to) || mv.is_capture() != enemy.contains(to) {
        return false;
    }
    let king = pos.king_square(us);
    let piece = pos.piece_on(from).expect("own piece").piece_type();
    if piece == PieceType::Pawn {
        let up: i8 = if us == Color::White { 8 } else { -8 };
        let (start_rank, last_rank) = if us == Color::White { (1, 7) } else { (6, 0) };
        if mv.is_promotion() != (to.rank() == last_rank) {
            return false;
        }
        let distance = to as i8 - from as i8;
        let reaches = if mv.is_capture() {
            attacks::pawn(us, from).contains(to)
        } else if mv.is_double_push() {
            distance == 2 * up && from.rank() == start_rank && !occupied.contains(from.offset(up))
        } else {
            distance == up
        };
        if !reaches {
            return false;
        }
    } else {
        if mv.is_promotion() || mv.is_double_push() {
            return false;
        }
        let reach = match piece {
            PieceType::Knight => attacks::knight(from),
            PieceType::Bishop => attacks::bishop(from, occupied),
            PieceType::Rook => attacks::rook(from, occupied),
            PieceType::Queen => attacks::queen(from, occupied),
            _ => attacks::king(from),
        };
        if !reach.contains(to) {
            return false;
        }
        if piece == PieceType::King {
            return !pos.is_attacked_by(to, !us, occupied ^ from.bb());
        }
    }
    let checkers = pos.checkers();
    if checkers.any() {
        let checker = checkers.lsb();
        if to != checker && !attacks::between(king, checker).contains(to) {
            return false;
        }
    }
    !pinned_pieces(pos, us, king, occupied).contains(from) || attacks::line(king, from).contains(to)
}

/// Per-position data shared by all piece generators.
struct Context {
    king: Square,
    enemy: Bitboard,
    occupied: Bitboard,
    /// Destination filter: check evasion squares and the noisy/quiet split.
    targets: Bitboard,
    check_mask: Bitboard,
    pinned: Bitboard,
}

impl Context {
    /// A pinned piece moving off its pin line exposes the king.
    #[inline(always)]
    fn pin_allows(&self, from: Square, to: Square) -> bool {
        !self.pinned.contains(from) || attacks::line(self.king, from).contains(to)
    }
}

fn generate<const NOISY: bool, const QUIET: bool>(pos: &Position, list: &mut MoveList) {
    let us = pos.side_to_move();
    let them = !us;
    let own = pos.color(us);
    let enemy = pos.color(them);
    let occupied = own | enemy;
    let king = pos.king_square(us);

    let mut mode_targets = Bitboard::EMPTY;
    if NOISY {
        mode_targets |= enemy;
    }
    if QUIET {
        mode_targets |= !occupied;
    }

    // King moves: test destinations with the king lifted so it cannot hide
    // behind itself on a slider ray.
    let without_king = occupied ^ king.bb();
    let king_targets = attacks::king(king) & mode_targets;
    for to in king_targets {
        if !pos.is_attacked_by(to, them, without_king) {
            let f = if enemy.contains(to) {
                flag::CAPTURE
            } else {
                flag::QUIET
            };
            list.push(Move::new(king, to, f));
        }
    }

    let checkers = pos.checkers();
    if checkers.more_than_one() {
        return;
    }
    let check_mask = if checkers.any() {
        let checker = checkers.lsb();
        attacks::between(king, checker) | checker.bb()
    } else {
        Bitboard::ALL
    };

    let ctx = Context {
        king,
        enemy,
        occupied,
        targets: mode_targets & check_mask,
        check_mask,
        pinned: pinned_pieces(pos, us, king, occupied),
    };

    match us {
        Color::White => pawn_moves::<true, NOISY, QUIET>(pos, &ctx, list),
        Color::Black => pawn_moves::<false, NOISY, QUIET>(pos, &ctx, list),
    }

    // Pinned knights can never move.
    for from in pos.pieces_of(us, PieceType::Knight) & !ctx.pinned {
        push_targets(list, from, attacks::knight(from) & ctx.targets, enemy);
    }

    let queens = pos.pieces_of(us, PieceType::Queen);
    for from in pos.pieces_of(us, PieceType::Bishop) | queens {
        let mut t = attacks::bishop(from, occupied) & ctx.targets;
        if ctx.pinned.contains(from) {
            t &= attacks::line(king, from);
        }
        push_targets(list, from, t, enemy);
    }
    for from in pos.pieces_of(us, PieceType::Rook) | queens {
        let mut t = attacks::rook(from, occupied) & ctx.targets;
        if ctx.pinned.contains(from) {
            t &= attacks::line(king, from);
        }
        push_targets(list, from, t, enemy);
    }

    if QUIET && checkers.is_empty() {
        castling_moves(pos, &ctx, us, list);
    }
}

/// Own pieces that are the only blocker between the king and an enemy slider.
#[inline(always)]
fn pinned_pieces(pos: &Position, us: Color, king: Square, occupied: Bitboard) -> Bitboard {
    let them = !us;
    let enemy = pos.color(them);
    let queens = pos.pieces_of(them, PieceType::Queen);
    // X-ray through own pieces: only enemy pieces block the scan.
    let snipers = (attacks::rook(king, enemy) & (pos.pieces_of(them, PieceType::Rook) | queens))
        | (attacks::bishop(king, enemy) & (pos.pieces_of(them, PieceType::Bishop) | queens));
    let own = pos.color(us);
    let mut pinned = Bitboard::EMPTY;
    for sniper in snipers {
        let blockers = attacks::between(king, sniper) & occupied;
        if !blockers.more_than_one() && (blockers & own).any() {
            pinned |= blockers;
        }
    }
    pinned
}

#[inline(always)]
fn push_targets(list: &mut MoveList, from: Square, targets: Bitboard, enemy: Bitboard) {
    for to in targets & enemy {
        list.push(Move::new(from, to, flag::CAPTURE));
    }
    for to in targets & !enemy {
        list.push(Move::new(from, to, flag::QUIET));
    }
}

/// Pawn moves generated set-wise. `WHITE` is a const parameter so all
/// direction logic folds away at compile time.
fn pawn_moves<const WHITE: bool, const NOISY: bool, const QUIET: bool>(
    pos: &Position,
    ctx: &Context,
    list: &mut MoveList,
) {
    let us = if WHITE { Color::White } else { Color::Black };
    let up: i8 = if WHITE { 8 } else { -8 };
    let up_west: i8 = if WHITE { 7 } else { -9 };
    let up_east: i8 = if WHITE { 9 } else { -7 };
    let push = |b: Bitboard| if WHITE { b.north() } else { b.south() };
    let capture_west = |b: Bitboard| {
        if WHITE {
            b.north_west()
        } else {
            b.south_west()
        }
    };
    let capture_east = |b: Bitboard| {
        if WHITE {
            b.north_east()
        } else {
            b.south_east()
        }
    };
    let (double_rank, promo_from) = if WHITE {
        (Bitboard::RANK_3, Bitboard::RANK_7)
    } else {
        (Bitboard::RANK_6, Bitboard::RANK_2)
    };

    let pawns = pos.pieces_of(us, PieceType::Pawn);
    let empty = !ctx.occupied;
    let promoting = pawns & promo_from;
    let regular = pawns & !promo_from;

    let mut emit = |targets: Bitboard, delta: i8, flags: u16| {
        for to in targets {
            let from = to.offset(-delta);
            if ctx.pin_allows(from, to) {
                list.push(Move::new(from, to, flags));
            }
        }
    };

    if QUIET {
        let single = push(regular) & empty;
        let double = push(single & double_rank) & empty;
        emit(single & ctx.check_mask, up, flag::QUIET);
        emit(double & ctx.check_mask, 2 * up, flag::DOUBLE_PUSH);
    }
    if NOISY {
        let capturable = ctx.enemy & ctx.check_mask;
        emit(capture_west(regular) & capturable, up_west, flag::CAPTURE);
        emit(capture_east(regular) & capturable, up_east, flag::CAPTURE);
    }

    if promoting.any() {
        let capturable = ctx.enemy & ctx.check_mask;
        for (targets, delta, capture) in [
            (push(promoting) & empty & ctx.check_mask, up, false),
            (capture_west(promoting) & capturable, up_west, true),
            (capture_east(promoting) & capturable, up_east, true),
        ] {
            for to in targets {
                let from = to.offset(-delta);
                if !ctx.pin_allows(from, to) {
                    continue;
                }
                if NOISY {
                    list.push(Move::new_promotion(from, to, PieceType::Queen, capture));
                }
                if QUIET {
                    for piece in [PieceType::Knight, PieceType::Rook, PieceType::Bishop] {
                        list.push(Move::new_promotion(from, to, piece, capture));
                    }
                }
            }
        }
    }

    if NOISY && let Some(ep) = pos.en_passant() {
        en_passant_moves(pos, ctx, us, ep, up, list);
    }
}

fn en_passant_moves(
    pos: &Position,
    ctx: &Context,
    us: Color,
    ep: Square,
    up: i8,
    list: &mut MoveList,
) {
    let captured = ep.offset(-up);
    // In check, en passant must remove the checker (or land on the block square).
    if !(ctx.check_mask.contains(captured) || ctx.check_mask.contains(ep)) {
        return;
    }
    let them = !us;
    let queens = pos.pieces_of(them, PieceType::Queen);
    let orthogonal = pos.pieces_of(them, PieceType::Rook) | queens;
    let diagonal = pos.pieces_of(them, PieceType::Bishop) | queens;
    for from in attacks::pawn(them, ep) & pos.pieces_of(us, PieceType::Pawn) {
        // Both pawns leave their squares; verify no slider then sees the king.
        // This also covers ordinary pins of the capturing pawn.
        let after = (ctx.occupied ^ from.bb() ^ captured.bb()) | ep.bb();
        if (attacks::rook(ctx.king, after) & orthogonal).is_empty()
            && (attacks::bishop(ctx.king, after) & diagonal).is_empty()
        {
            list.push(Move::new(from, ep, flag::EN_PASSANT));
        }
    }
}

fn castling_moves(pos: &Position, ctx: &Context, us: Color, list: &mut MoveList) {
    let king = ctx.king;
    for side in CastleSide::ALL {
        let Some(rook) = pos.castling_rook(us, side) else {
            continue;
        };
        let (king_file, rook_file) = side.destination_files();
        let king_to = Square::new(king_file, king.rank());
        let rook_to = Square::new(rook_file, king.rank());

        // King and rook are lifted: they may pass over or land on each
        // other's squares (Chess960), and the rook may no longer shield the
        // king from an attack along the back rank.
        let lifted = ctx.occupied ^ king.bb() ^ rook.bb();
        let king_path = attacks::between(king, king_to) | king_to.bb();
        let rook_path = attacks::between(rook, rook_to) | rook_to.bb();
        if ((king_path | rook_path) & lifted).any() {
            continue;
        }
        if king_path
            .into_iter()
            .any(|sq| pos.is_attacked_by(sq, !us, lifted))
        {
            continue;
        }
        list.push(Move::new(king, rook, flag::CASTLE));
    }
}
