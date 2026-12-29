//! Move ordering.
//!
//! Good ordering is what makes alpha-beta efficient: the earlier the best
//! move is searched, the more of the remaining tree is cut off.
//!
//! Current scheme: the transposition-table move first, then captures and
//! promotions ordered by MVV-LVA (most valuable victim, then least valuable
//! attacker), then the two killer moves of the ply, then the remaining quiet
//! moves by history score (butterfly plus continuation history), then
//! captures that lose material, then under-promotions.

use chess_core::moves::{List, MAX_MOVES};
use chess_core::{Bitboard, Color, Move, MoveList, Piece, PieceType, Position, Square, attacks};

use crate::params;
use crate::see::see_ge;

/// Above all others, and small enough for a [`key`].
const TT_MOVE: i32 = 1 << 22;
/// Noisy moves sort above quiet moves unless they lose material.
const NOISY_BASE: i32 = 1 << 20;
/// Moves losing noisy moves below all quiets, but above under-promotions.
const LOSING_PENALTY: i32 = 2 * NOISY_BASE;
/// Killers sort below noisy moves and above any history score.
const KILLER_BASE: i32 = 1 << 19;
const UNDERPROMOTION: i32 = -NOISY_BASE - (1 << 11);

/// Bound of the history scores; the gravity update never leaves it.
const MAX_HISTORY: i32 = 16_384;

/// Piece types a noisy move can take, plus none (promotion).
const VICTIMS: usize = 6;
/// Keeps noisy moves above `NOISY_BASE` whatever their history.
const NOISY_OFFSET: i32 = 1 << 10;
/// Noisy history score per point of ordering score (a pawn is 16).
const NOISY_DIVISOR: i32 = 256;

/// Number of (piece, destination) pairs.
pub(crate) const PIECE_SQUARES: usize = 12 * 64;

/// A continuation context: an earlier move of the current path, as the
/// offset of its (piece, destination) table. See [`continuation`].
pub(crate) type Continuation = Option<usize>;

/// What the history of quiet moves at a node depends on.
#[derive(Clone, Copy)]
pub(crate) struct Context {
    /// The moves one and two plies before the node.
    pub(crate) conts: [Continuation; 2],
    /// Squares the opponent attacks.
    pub(crate) threats: Bitboard,
}

impl Context {
    pub(crate) const NONE: Context = Context {
        conts: [None; 2],
        threats: Bitboard::EMPTY,
    };
}

/// Squares attacked by the opponent of the side to move.
pub(crate) fn threats(pos: &Position) -> Bitboard {
    let them = !pos.side_to_move();
    let occupied = pos.occupied();
    let queens = pos.pieces_of(them, PieceType::Queen);
    let pawns = pos.pieces_of(them, PieceType::Pawn);
    let mut attacked = match them {
        Color::White => pawns.north_east() | pawns.north_west(),
        Color::Black => pawns.south_east() | pawns.south_west(),
    } | attacks::king(pos.king_square(them));
    for sq in pos.pieces_of(them, PieceType::Knight) {
        attacked |= attacks::knight(sq);
    }
    for sq in pos.pieces_of(them, PieceType::Bishop) | queens {
        attacked |= attacks::bishop(sq, occupied);
    }
    for sq in pos.pieces_of(them, PieceType::Rook) | queens {
        attacked |= attacks::rook(sq, occupied);
    }
    attacked
}

/// The context of a move of `piece` to `to`.
pub(crate) fn continuation(piece: Piece, to: Square) -> usize {
    piece_square(piece, to) * PIECE_SQUARES
}

pub(crate) fn piece_square(piece: Piece, to: Square) -> usize {
    piece.index() * 64 + to.index()
}

/// History of quiet moves: how often a move caused a beta cutoff, weighted
/// by depth and decayed by failures. Butterfly history indexes the move by
/// (side, from and to square attacked or not, from, to); continuation history by (piece, to) of the move and of
/// the moves one and two plies earlier, so it learns replies and
/// follow-ups.
pub(crate) struct History {
    butterfly: Box<[[[i16; 64]; 64]; 8]>,
    continuation: Box<[i16]>,
    /// Captures and promotions by (piece, destination) and victim.
    noisy: Box<[[i16; VICTIMS]; PIECE_SQUARES]>,
}

impl History {
    pub(crate) fn new() -> History {
        History {
            butterfly: Box::new([[[0; 64]; 64]; 8]),
            continuation: vec![0; PIECE_SQUARES * PIECE_SQUARES].into_boxed_slice(),
            noisy: Box::new([[0; VICTIMS]; PIECE_SQUARES]),
        }
    }

    /// Ordering score of the quiet move `mv` in `pos`.
    pub(crate) fn get(&self, pos: &Position, mv: Move, context: &Context) -> i32 {
        let table = butterfly_table(pos, mv, context.threats);
        let butterfly = i32::from(self.butterfly[table][mv.from().index()][mv.to().index()]);
        let index = piece_square(moved_piece(pos, mv), mv.to());
        context
            .conts
            .iter()
            .flatten()
            .map(|&c| i32::from(self.continuation[c + index]))
            .sum::<i32>()
            + butterfly
    }

    /// Rewards `best`, which caused a cutoff at `depth`, and penalises the
    /// quiet moves searched before it.
    pub(crate) fn update(
        &mut self,
        pos: &Position,
        context: &Context,
        best: Move,
        failed: &[Move],
        depth: i32,
    ) {
        let bonus = (params::history_bonus() * depth).min(params::history_max_bonus());
        self.apply(pos, context, best, bonus);
        for &mv in failed {
            self.apply(pos, context, mv, -bonus);
        }
    }

    fn get_noisy(&self, pos: &Position, mv: Move) -> i32 {
        let index = piece_square(moved_piece(pos, mv), mv.to());
        i32::from(self.noisy[index][victim(pos, mv)])
    }

    /// Rewards `best` if it is noisy, and penalises the noisy moves
    /// searched before the cutoff at `depth`.
    pub(crate) fn update_noisy(&mut self, pos: &Position, best: Move, failed: &[Move], depth: i32) {
        let bonus = (150 * depth).min(1_500);
        let mut apply = |mv, bonus| {
            let index = piece_square(moved_piece(pos, mv), mv.to());
            gravity(&mut self.noisy[index][victim(pos, mv)], bonus);
        };
        if !is_quiet(best) {
            apply(best, bonus);
        }
        for &mv in failed {
            apply(mv, -bonus);
        }
    }

    fn apply(&mut self, pos: &Position, context: &Context, mv: Move, bonus: i32) {
        let table = butterfly_table(pos, mv, context.threats);
        gravity(
            &mut self.butterfly[table][mv.from().index()][mv.to().index()],
            bonus,
        );
        let index = piece_square(moved_piece(pos, mv), mv.to());
        for &c in context.conts.iter().flatten() {
            gravity(&mut self.continuation[c + index], bonus);
        }
    }
}

/// Butterfly table of `mv`: by side and by whether it leaves an attacked
/// square and enters one.
fn butterfly_table(pos: &Position, mv: Move, threats: Bitboard) -> usize {
    pos.side_to_move().index() * 4
        + usize::from(threats.contains(mv.from())) * 2
        + usize::from(threats.contains(mv.to()))
}

/// Gravity update: the closer an entry is to the bound, the smaller the
/// step towards it, so `|entry| <= MAX_HISTORY` always holds.
fn gravity(entry: &mut i16, bonus: i32) {
    let value = i32::from(*entry);
    let value = value + bonus - value * bonus.abs() / MAX_HISTORY;
    *entry = value as i16;
}

/// Victim index of a noisy move; the king's stands for none.
fn victim(pos: &Position, mv: Move) -> usize {
    if mv.is_en_passant() {
        return PieceType::Pawn.index();
    }
    pos.piece_on(mv.to())
        .map_or(PieceType::King, |p| p.piece_type())
        .index()
}

/// The piece `mv` moves in `pos`.
pub(crate) fn moved_piece(pos: &Position, mv: Move) -> Piece {
    pos.piece_on(mv.from()).expect("move from an empty square")
}

/// Quiet moves that recently caused a beta cutoff at the same ply.
pub(crate) type Killers = [Move; 2];

/// Records a quiet cutoff move as the newest killer.
pub(crate) fn push_killer(killers: &mut Killers, mv: Move) {
    if killers[0] != mv {
        killers[1] = killers[0];
        killers[0] = mv;
    }
}

/// Moves that are neither captures nor promotions.
pub(crate) const fn is_quiet(mv: Move) -> bool {
    !mv.is_capture() && !mv.is_promotion()
}

/// Ordering value per piece type (pawn … king).
const ORDER_VALUE: [i32; 6] = [1, 3, 3, 5, 9, 0];

/// Bits of a key that hold the position in the list.
const POSITION_BITS: u32 = 8;
const LAST_POSITION: usize = (1 << POSITION_BITS) - 1;

/// Joins the score of a move with its position in the list, so that the
/// maximum of the keys tells both, the first position among equal scores.
fn key(score: i32, position: usize) -> i32 {
    const { assert!(MAX_MOVES <= LAST_POSITION + 1) };
    score << POSITION_BITS | (LAST_POSITION - position) as i32
}

/// Score and position of a key.
fn split(key: i32) -> (i32, usize) {
    let position = LAST_POSITION - (key as usize & LAST_POSITION);
    (key >> POSITION_BITS, position)
}

/// The [`key`] of each move of a list. The caller keeps them, because the
/// picker itself is moved around, which would copy the whole list.
pub(crate) type Keys = List<i32, MAX_MOVES>;

/// Hands out moves best-first, sorting lazily (selection sort): after a
/// beta cutoff the remaining moves are never sorted. Whether a noisy move
/// loses material is likewise only determined when its turn comes.
pub(crate) struct MovePicker<'a> {
    pos: &'a Position,
    moves: &'a mut MoveList,
    keys: &'a mut Keys,
    next: usize,
    /// End of the moves still to be handed out.
    end: usize,
    skip_losing: bool,
}

impl<'a> MovePicker<'a> {
    /// `tt_move` (or `Move::NULL`) is searched first if it is in `moves`.
    /// `keys` is only storage, its content does not matter.
    pub(crate) fn new(
        pos: &'a Position,
        moves: &'a mut MoveList,
        keys: &'a mut Keys,
        tt_move: Move,
        killers: &Killers,
        history: &History,
        context: &Context,
    ) -> MovePicker<'a> {
        keys.clear();
        for (position, &mv) in moves.iter().enumerate() {
            let score = if mv == tt_move {
                TT_MOVE
            } else if !is_quiet(mv) {
                score_move(pos, mv) + NOISY_OFFSET + history.get_noisy(pos, mv) / NOISY_DIVISOR
            } else if mv == killers[0] {
                KILLER_BASE + 1
            } else if mv == killers[1] {
                KILLER_BASE
            } else {
                history.get(pos, mv, context)
            };
            keys.push(key(score, position));
        }
        let end = moves.len();
        MovePicker {
            pos,
            moves,
            keys,
            next: 0,
            end,
            skip_losing: false,
        }
    }

    /// Drops captures that lose material instead of handing them out last.
    pub(crate) fn skip_losing_captures(mut self, skip: bool) -> MovePicker<'a> {
        self.skip_losing = skip;
        self
    }

    /// Drops all remaining quiet moves at once, which is much cheaper than
    /// picking them one by one to ignore them.
    pub(crate) fn skip_quiets(&mut self) {
        let mut end = self.next;
        for i in self.next..self.end {
            if !is_quiet(self.moves[i]) {
                self.swap(end, i);
                end += 1;
            }
        }
        self.end = end;
    }

    /// Exchanges two moves together with their scores.
    fn swap(&mut self, i: usize, j: usize) {
        self.moves.swap(i, j);
        let [a, b] = [i, j].map(|position| split(self.keys[position]).0);
        self.keys[i] = key(b, i);
        self.keys[j] = key(a, j);
    }
}

impl Iterator for MovePicker<'_> {
    type Item = Move;

    fn next(&mut self) -> Option<Move> {
        while self.next < self.end {
            let keys = &self.keys[self.next..self.end];
            let (score, best) = split(keys.iter().fold(i32::MIN, |max, &key| max.max(key)));
            let mv = self.moves[best];
            let losing = (NOISY_BASE..TT_MOVE).contains(&score) && !see_ge(self.pos, mv, 0);
            if losing && !self.skip_losing {
                self.keys[best] = key(score - LOSING_PENALTY, best);
                continue;
            }
            self.swap(self.next, best);
            self.next += 1;
            if !losing {
                return Some(mv);
            }
        }
        None
    }
}

pub(crate) fn score_move(pos: &Position, mv: Move) -> i32 {
    match mv.promotion() {
        Some(PieceType::Queen) => {}
        Some(_) => return UNDERPROMOTION,
        None if !mv.is_capture() => return 0,
        None => {}
    }
    let victim = if mv.is_en_passant() {
        PieceType::Pawn
    } else {
        pos.piece_on(mv.to())
            .map_or(PieceType::King, |p| p.piece_type())
    };
    let attacker = pos
        .piece_on(mv.from())
        .map_or(PieceType::King, |p| p.piece_type());
    let victim_value = if mv.is_capture() {
        ORDER_VALUE[victim.index()]
    } else {
        0
    };
    let promotion_value = if mv.is_promotion() {
        ORDER_VALUE[PieceType::Queen.index()]
    } else {
        0
    };
    NOISY_BASE + 16 * (victim_value + promotion_value) - ORDER_VALUE[attacker.index()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_core::movegen::legal_moves;

    const NO_KILLERS: Killers = [Move::NULL; 2];
    const NO_CONTEXT: Context = Context::NONE;

    #[test]
    fn picker_yields_every_move_once_and_losing_captures_last() {
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let moves = legal_moves(&pos);
        let picked: Vec<Move> = MovePicker::new(
            &pos,
            &mut moves.clone(),
            &mut Keys::new(),
            Move::NULL,
            &NO_KILLERS,
            &History::new(),
            &NO_CONTEXT,
        )
        .collect();
        assert_eq!(picked.len(), moves.len());
        for mv in moves.iter() {
            assert!(picked.contains(mv));
        }
        let scores: Vec<i32> = picked
            .iter()
            .map(|&m| {
                let losing = !is_quiet(m) && !see_ge(&pos, m, 0);
                score_move(&pos, m) - if losing { LOSING_PENALTY } else { 0 }
            })
            .collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
        assert!(scores.last().unwrap() < &0);

        let winning = scores.iter().filter(|&&s| s >= 0).count();
        let kept = MovePicker::new(
            &pos,
            &mut moves.clone(),
            &mut Keys::new(),
            Move::NULL,
            &NO_KILLERS,
            &History::new(),
            &NO_CONTEXT,
        )
        .skip_losing_captures(true)
        .count();
        assert_eq!(kept, winning);
    }

    #[test]
    fn skipping_quiets_keeps_every_other_move() {
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let moves = legal_moves(&pos);
        let pick = |skip: bool| -> Vec<Move> {
            let mut list = moves.clone();
            let mut keys = Keys::new();
            let mut picker = MovePicker::new(
                &pos,
                &mut list,
                &mut keys,
                Move::NULL,
                &NO_KILLERS,
                &History::new(),
                &NO_CONTEXT,
            );
            let first = picker.next();
            if skip {
                picker.skip_quiets();
            }
            first.into_iter().chain(picker).collect()
        };
        let mut noisy = pick(false);
        noisy.retain(|&mv| !is_quiet(mv));
        let mut kept = pick(true);
        assert!(noisy.len() > 3 && noisy.len() < moves.len());
        // Equal scores may come in a different order.
        noisy.sort_by_key(|mv| mv.raw());
        kept.sort_by_key(|mv| mv.raw());
        assert_eq!(kept, noisy);
    }

    #[test]
    fn keys_order_by_score_then_position() {
        let scores = [
            TT_MOVE,
            NOISY_BASE,
            1,
            0,
            -1,
            UNDERPROMOTION - LOSING_PENALTY,
        ];
        let keys: Vec<i32> = (scores.iter())
            .flat_map(|&score| [0, 1, LAST_POSITION].map(|position| key(score, position)))
            .collect();
        assert!(keys.is_sorted_by(|a, b| a > b), "{keys:?}");
        assert_eq!(split(key(-5, 7)), (-5, 7));
        assert_eq!(split(key(TT_MOVE, LAST_POSITION)), (TT_MOVE, LAST_POSITION));
    }

    #[test]
    fn tt_move_comes_first() {
        let pos = Position::startpos();
        let tt_move = pos.parse_uci_move("g2g3", false).unwrap();
        let first = MovePicker::new(
            &pos,
            &mut legal_moves(&pos),
            &mut Keys::new(),
            tt_move,
            &NO_KILLERS,
            &History::new(),
            &NO_CONTEXT,
        )
        .next();
        assert_eq!(first, Some(tt_move));
    }

    #[test]
    fn mvv_lva_prefers_valuable_victims_and_cheap_attackers() {
        // Pawn and queen can both take the rook on d5.
        let pos = Position::from_fen("4k3/8/8/3r4/2P1p3/8/8/3QK3 w - - 0 1").unwrap();
        let score = |uci: &str| score_move(&pos, pos.parse_uci_move(uci, false).unwrap());
        assert!(score("c4d5") > score("d1d5"));
        assert!(score("d1d5") > score("d1d2"));
        assert_eq!(score("d1d2"), 0);
    }

    #[test]
    fn quiet_order_is_killers_then_history_below_captures() {
        let pos = Position::from_fen("4k3/8/8/3r4/8/8/8/3QK3 w - - 0 1").unwrap();
        let mv = |uci: &str| pos.parse_uci_move(uci, false).unwrap();
        let mut history = History::new();
        history.update(&pos, &NO_CONTEXT, mv("d1a4"), &[], 10);
        let killers = [mv("d1h5"), mv("e1f2")];
        let picked: Vec<Move> = MovePicker::new(
            &pos,
            &mut legal_moves(&pos),
            &mut Keys::new(),
            Move::NULL,
            &killers,
            &history,
            &NO_CONTEXT,
        )
        .collect();
        assert_eq!(
            &picked[..4],
            &[mv("d1d5"), mv("d1h5"), mv("e1f2"), mv("d1a4")]
        );
    }

    #[test]
    fn history_stays_bounded_and_rewards_and_penalises() {
        let pos = Position::startpos();
        let (good, bad) = (
            pos.parse_uci_move("e2e4", false).unwrap(),
            pos.parse_uci_move("a2a3", false).unwrap(),
        );
        // After 1. e4 e5: the knight's reply to ...e5 is remembered.
        let reply =
            Position::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2")
                .unwrap();
        let knight = reply.parse_uci_move("g1f3", false).unwrap();
        let pawn = reply.piece_on(Square::E5).unwrap();
        let context = Context {
            conts: [Some(continuation(pawn, Square::E5)), None],
            ..NO_CONTEXT
        };

        let mut history = History::new();
        for _ in 0..1_000 {
            history.update(&pos, &NO_CONTEXT, good, &[bad], 20);
            history.update(&reply, &context, knight, &[], 20);
        }
        let get = |p: &Position, mv, c: &Context| history.get(p, mv, c);
        assert!((MAX_HISTORY - 1_500..=MAX_HISTORY).contains(&get(&pos, good, &NO_CONTEXT)));
        assert!((-MAX_HISTORY..=-MAX_HISTORY + 1_500).contains(&get(&pos, bad, &NO_CONTEXT)));
        // The same move for the other side has no history.
        let black =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(get(&black, good, &NO_CONTEXT), 0);
        // Butterfly plus continuation, each near the bound.
        assert!(get(&reply, knight, &context) > MAX_HISTORY * 3 / 2);
        assert!(get(&reply, knight, &NO_CONTEXT) <= MAX_HISTORY);
    }

    #[test]
    fn threats_match_attackers_of_every_square() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let them = pos.color(!pos.side_to_move());
            for sq in !Bitboard::EMPTY {
                let attacked = (pos.attackers_to(sq, pos.occupied()) & them).any();
                assert_eq!(threats(&pos).contains(sq), attacked, "{fen} {sq:?}");
            }
        }
    }

    #[test]
    fn killer_push_keeps_two_distinct_moves() {
        let pos = Position::startpos();
        let (a, b) = (
            pos.parse_uci_move("e2e4", false).unwrap(),
            pos.parse_uci_move("d2d4", false).unwrap(),
        );
        let mut killers = NO_KILLERS;
        push_killer(&mut killers, a);
        push_killer(&mut killers, a);
        assert_eq!(killers, [a, Move::NULL]);
        push_killer(&mut killers, b);
        assert_eq!(killers, [b, a]);
    }
}
