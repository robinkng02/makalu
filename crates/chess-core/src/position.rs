//! Board state and move execution.
//!
//! `Position` is a small `Copy` value (about 160 bytes). Search uses
//! copy-make: copy the parent, then apply the move to the copy. There is no
//! unmake, so state can never drift out of sync.

use std::fmt;

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::moves::Move;
use crate::types::{CastleSide, CastlingRights, Color, Piece, PieceType, Square};
use crate::zobrist::KEYS;

#[derive(Clone, Copy)]
pub struct Position {
    pub(crate) board: [Option<Piece>; 64],
    pub(crate) pieces: [Bitboard; 6],
    pub(crate) colors: [Bitboard; 2],
    /// Enemy pieces giving check to the side to move.
    pub(crate) checkers: Bitboard,
    pub(crate) hash: u64,
    /// Castling rook squares, indexed by [colour][side]; only meaningful while
    /// the matching right is set.
    pub(crate) castle_rooks: [[Square; 2]; 2],
    pub(crate) castling: CastlingRights,
    pub(crate) side: Color,
    /// Set only if an en-passant capture is pseudo-legally possible, so equal
    /// positions always have equal hashes and FENs.
    pub(crate) en_passant: Option<Square>,
    pub(crate) halfmove_clock: u16,
    pub(crate) fullmove_number: u16,
}

impl Position {
    pub(crate) const fn empty() -> Position {
        Position {
            board: [None; 64],
            pieces: [Bitboard::EMPTY; 6],
            colors: [Bitboard::EMPTY; 2],
            checkers: Bitboard::EMPTY,
            hash: 0,
            castle_rooks: [[Square::H1, Square::A1], [Square::H8, Square::A8]],
            castling: CastlingRights::NONE,
            side: Color::White,
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }

    pub fn startpos() -> Position {
        Position::from_fen(crate::fen::START_FEN).expect("start FEN is valid")
    }

    // ----- Accessors -------------------------------------------------------

    #[inline(always)]
    pub fn side_to_move(&self) -> Color {
        self.side
    }

    #[inline(always)]
    pub fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.board[sq.index()]
    }

    #[inline(always)]
    pub fn pieces(&self, piece_type: PieceType) -> Bitboard {
        self.pieces[piece_type.index()]
    }

    #[inline(always)]
    pub fn color(&self, color: Color) -> Bitboard {
        self.colors[color.index()]
    }

    #[inline(always)]
    pub fn pieces_of(&self, color: Color, piece_type: PieceType) -> Bitboard {
        self.colors[color.index()] & self.pieces[piece_type.index()]
    }

    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces_of(color, PieceType::King).lsb()
    }

    #[inline(always)]
    pub fn checkers(&self) -> Bitboard {
        self.checkers
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers.any()
    }

    #[inline(always)]
    pub fn castling_rights(&self) -> CastlingRights {
        self.castling
    }

    /// Rook square for a castling right, if that right is still available.
    #[inline(always)]
    pub fn castling_rook(&self, color: Color, side: CastleSide) -> Option<Square> {
        self.castling
            .has(color, side)
            .then(|| self.castle_rooks[color.index()][side.index()])
    }

    #[inline(always)]
    pub fn en_passant(&self) -> Option<Square> {
        self.en_passant
    }

    #[inline(always)]
    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    #[inline(always)]
    pub fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    #[inline(always)]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// No side can force mate: kings plus at most one minor piece each.
    pub fn is_insufficient_material(&self) -> bool {
        let heavy = self.pieces(PieceType::Pawn)
            | self.pieces(PieceType::Rook)
            | self.pieces(PieceType::Queen);
        if heavy.any() {
            return false;
        }
        let minors = self.pieces(PieceType::Knight) | self.pieces(PieceType::Bishop);
        Color::ALL
            .iter()
            .all(|&c| !(minors & self.color(c)).more_than_one())
    }

    // ----- Attack queries --------------------------------------------------

    /// All pieces of both colours attacking `sq`, given occupancy `occupied`.
    #[inline]
    pub fn attackers_to(&self, sq: Square, occupied: Bitboard) -> Bitboard {
        let diagonal = self.pieces(PieceType::Bishop) | self.pieces(PieceType::Queen);
        let orthogonal = self.pieces(PieceType::Rook) | self.pieces(PieceType::Queen);
        (attacks::pawn(Color::Black, sq) & self.pieces_of(Color::White, PieceType::Pawn))
            | (attacks::pawn(Color::White, sq) & self.pieces_of(Color::Black, PieceType::Pawn))
            | (attacks::knight(sq) & self.pieces(PieceType::Knight))
            | (attacks::king(sq) & self.pieces(PieceType::King))
            | (attacks::bishop(sq, occupied) & diagonal)
            | (attacks::rook(sq, occupied) & orthogonal)
    }

    /// Whether any piece of `by` attacks `sq`, given occupancy `occupied`.
    #[inline]
    pub fn is_attacked_by(&self, sq: Square, by: Color, occupied: Bitboard) -> bool {
        let them = self.color(by);
        let leapers = (attacks::pawn(!by, sq) & self.pieces(PieceType::Pawn))
            | (attacks::knight(sq) & self.pieces(PieceType::Knight))
            | (attacks::king(sq) & self.pieces(PieceType::King));
        if (leapers & them).any() {
            return true;
        }
        let queens = self.pieces(PieceType::Queen);
        let diagonal = (self.pieces(PieceType::Bishop) | queens) & them;
        let orthogonal = (self.pieces(PieceType::Rook) | queens) & them;
        (attacks::bishop(sq, occupied) & diagonal).any()
            || (attacks::rook(sq, occupied) & orthogonal).any()
    }

    // ----- Move execution --------------------------------------------------

    /// Passes the turn without moving, for null-move pruning.
    ///
    /// Must not be called in check: the side to move would leave its king
    /// en prise. The opponent cannot be in check afterwards, because it was
    /// not in check before (the position is legal).
    pub fn make_null_move(&mut self) {
        debug_assert!(!self.in_check(), "make_null_move: side to move is in check");
        if let Some(ep) = self.en_passant.take() {
            self.hash ^= KEYS.en_passant(ep);
        }
        self.halfmove_clock += 1;
        if self.side == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side = !self.side;
        self.hash ^= KEYS.side;
        self.checkers = Bitboard::EMPTY;

        debug_assert!(
            self.check_invariants().is_ok(),
            "{:?}",
            self.check_invariants()
        );
    }

    #[inline(always)]
    fn put_piece(&mut self, piece: Piece, sq: Square) {
        debug_assert!(self.board[sq.index()].is_none());
        let bb = sq.bb();
        self.board[sq.index()] = Some(piece);
        self.pieces[piece.piece_type().index()] |= bb;
        self.colors[piece.color().index()] |= bb;
        self.hash ^= KEYS.piece(piece, sq);
    }

    #[inline(always)]
    fn remove_piece(&mut self, sq: Square) -> Piece {
        let piece = self.board[sq.index()]
            .take()
            .expect("remove_piece: empty square");
        let bb = sq.bb();
        self.pieces[piece.piece_type().index()] ^= bb;
        self.colors[piece.color().index()] ^= bb;
        self.hash ^= KEYS.piece(piece, sq);
        piece
    }

    #[inline(always)]
    fn move_piece(&mut self, piece: Piece, from: Square, to: Square) {
        debug_assert!(self.board[to.index()].is_none());
        let bb = from.bb() | to.bb();
        self.board[from.index()] = None;
        self.board[to.index()] = Some(piece);
        self.pieces[piece.piece_type().index()] ^= bb;
        self.colors[piece.color().index()] ^= bb;
        self.hash ^= KEYS.piece(piece, from) ^ KEYS.piece(piece, to);
    }

    /// The hash after `mv`, exact unless the move castles, promotes or changes
    /// castling or en-passant rights. Good enough to prefetch table entries.
    #[inline(always)]
    pub fn likely_hash_after(&self, mv: Move) -> u64 {
        let (from, to) = (mv.from(), mv.to());
        let key = |square: Square, at| {
            self.board[square.index()].map_or(0, |piece| KEYS.piece(piece, at))
        };
        self.hash ^ KEYS.side ^ key(from, from) ^ key(from, to) ^ key(to, to)
    }

    /// Applies a legal move (as produced by the move generator).
    ///
    /// Passing a move that is not legal in this position is a logic error; it
    /// is caught by debug assertions or panics, never undefined behaviour.
    pub fn make_move(&mut self, mv: Move) {
        let us = self.side;
        let them = !us;
        let from = mv.from();
        let to = mv.to();
        let moved = self.board[from.index()].expect("make_move: no piece on from-square");
        debug_assert_eq!(moved.color(), us);

        if let Some(ep) = self.en_passant.take() {
            self.hash ^= KEYS.en_passant(ep);
        }
        self.halfmove_clock += 1;

        if mv.is_castle() {
            let side = if to.file() > from.file() {
                CastleSide::King
            } else {
                CastleSide::Queen
            };
            let (king_file, rook_file) = side.destination_files();
            let rook = self.remove_piece(to);
            self.remove_piece(from);
            self.put_piece(moved, Square::new(king_file, from.rank()));
            self.put_piece(rook, Square::new(rook_file, from.rank()));
        } else {
            if mv.is_capture() {
                let captured_sq = if mv.is_en_passant() {
                    Square::new(to.file(), from.rank())
                } else {
                    to
                };
                self.remove_piece(captured_sq);
                self.halfmove_clock = 0;
            }
            if let Some(promotion) = mv.promotion() {
                self.remove_piece(from);
                self.put_piece(Piece::new(us, promotion), to);
            } else {
                self.move_piece(moved, from, to);
            }
            if moved.piece_type() == PieceType::Pawn {
                self.halfmove_clock = 0;
                if mv.is_double_push() {
                    let ep = Square::new(from.file(), (from.rank() + to.rank()) / 2);
                    if (attacks::pawn(us, ep) & self.pieces_of(them, PieceType::Pawn)).any() {
                        self.en_passant = Some(ep);
                        self.hash ^= KEYS.en_passant(ep);
                    }
                }
            }
        }

        self.update_castling_rights(moved, from, to);

        self.side = them;
        self.hash ^= KEYS.side;
        if us == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.checkers = self.attackers_to(self.king_square(them), self.occupied()) & self.color(us);

        debug_assert!(
            self.check_invariants().is_ok(),
            "{:?}",
            self.check_invariants()
        );
    }

    #[inline(always)]
    fn update_castling_rights(&mut self, moved: Piece, from: Square, to: Square) {
        let old = self.castling;
        if old.is_empty() {
            return;
        }
        let mut new = old;
        if moved.piece_type() == PieceType::King {
            new.clear_color(moved.color());
        }
        for color in Color::ALL {
            for side in CastleSide::ALL {
                let rook = self.castle_rooks[color.index()][side.index()];
                if new.has(color, side) && (rook == from || rook == to) {
                    new.clear(color, side);
                }
            }
        }
        if new != old {
            self.castling = new;
            self.hash ^= KEYS.castling(old) ^ KEYS.castling(new);
        }
    }

    // ----- Validation ------------------------------------------------------

    /// Hash computed from scratch (reference for the incremental update).
    pub fn compute_hash(&self) -> u64 {
        let mut hash = 0;
        for i in 0..64u8 {
            let sq = Square::from_index_masked(i);
            if let Some(piece) = self.board[sq.index()] {
                hash ^= KEYS.piece(piece, sq);
            }
        }
        hash ^= KEYS.castling(self.castling);
        if let Some(ep) = self.en_passant {
            hash ^= KEYS.en_passant(ep);
        }
        if self.side == Color::Black {
            hash ^= KEYS.side;
        }
        hash
    }

    /// Verifies all redundant state is mutually consistent. Used by debug
    /// assertions and tests; returns a description of the first violation.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut pieces = [Bitboard::EMPTY; 6];
        let mut colors = [Bitboard::EMPTY; 2];
        for i in 0..64u8 {
            let sq = Square::from_index_masked(i);
            if let Some(p) = self.board[sq.index()] {
                pieces[p.piece_type().index()] |= sq.bb();
                colors[p.color().index()] |= sq.bb();
            }
        }
        if pieces != self.pieces || colors != self.colors {
            return Err("bitboards disagree with mailbox".into());
        }
        for color in Color::ALL {
            if self.pieces_of(color, PieceType::King).count() != 1 {
                return Err(format!("{color:?} must have exactly one king"));
            }
        }
        if self.hash != self.compute_hash() {
            return Err("incremental hash differs from recomputed hash".into());
        }
        let expected_checkers = self.attackers_to(self.king_square(self.side), self.occupied())
            & self.color(!self.side);
        if expected_checkers != self.checkers {
            return Err("cached checkers are stale".into());
        }
        if self.is_attacked_by(self.king_square(!self.side), self.side, self.occupied()) {
            return Err("side not to move is in check".into());
        }
        for color in Color::ALL {
            for side in CastleSide::ALL {
                if let Some(rook) = self.castling_rook(color, side)
                    && self.board[rook.index()] != Some(Piece::new(color, PieceType::Rook))
                {
                    return Err(format!("castling right without rook on {rook}"));
                }
            }
        }
        Ok(())
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, " {} ", rank + 1)?;
            for file in 0..8 {
                let c = self
                    .piece_on(Square::new(file, rank))
                    .map_or('.', Piece::to_char);
                write!(f, " {c}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "\n    a b c d e f g h\n")?;
        writeln!(f, "FEN:  {}", self.to_fen())?;
        write!(f, "Hash: {:016x}", self.hash)
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Position(\"{}\")", self.to_fen())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insufficient_material() {
        let insufficient = |fen| Position::from_fen(fen).unwrap().is_insufficient_material();
        assert!(insufficient("8/8/4k3/8/8/8/8/4K3 w - - 0 1"));
        assert!(insufficient("8/8/4k3/8/8/2N5/8/4K3 w - - 0 1"));
        assert!(insufficient("8/8/4k3/5b2/8/2N5/8/4K3 w - - 0 1"));
        assert!(!insufficient("8/8/4k3/8/8/2N5/3P4/4K3 w - - 0 1"));
        assert!(!insufficient("8/8/4k3/8/8/2N5/3B4/4K3 w - - 0 1"));
    }

    #[test]
    fn null_move_passes_turn_and_clears_en_passant() {
        let mut pos = Position::from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1").unwrap();
        pos.make_move(pos.parse_uci_move("e2e4", false).unwrap());
        assert!(pos.en_passant().is_some());

        let before = pos;
        pos.make_null_move();
        assert_eq!(pos.side_to_move(), Color::White);
        assert_eq!(pos.en_passant(), None);
        assert_eq!(pos.halfmove_clock(), before.halfmove_clock() + 1);
        assert_eq!(pos.fullmove_number(), before.fullmove_number() + 1);
        assert_eq!(pos.hash(), pos.compute_hash());
        assert!(!pos.in_check());
    }
}
