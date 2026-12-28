//! Compact 16-bit move encoding and a fixed-capacity move list.
//!
//! Layout: bits 0-5 from, bits 6-11 to, bits 12-15 flags.
//! Flag bit 2 marks captures, bit 3 promotions; for promotions the low two
//! bits select the piece (knight, bishop, rook, queen).
//!
//! Castling is encoded as "king captures own rook" (to = rook square). This
//! single encoding covers standard chess and Chess960 alike.

use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

use crate::types::{PieceType, Square};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

pub mod flag {
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const CASTLE: u16 = 2;
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    pub const PROMOTION: u16 = 8;
    pub const PROMOTION_CAPTURE: u16 = 12;
}

const PROMOTION_PIECES: [PieceType; 4] = [
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
];

impl Move {
    /// Placeholder value; never a legal move (from == to).
    pub const NULL: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flags: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flags << 12)
    }

    /// `piece` must be knight, bishop, rook or queen.
    #[inline(always)]
    pub const fn new_promotion(from: Square, to: Square, piece: PieceType, capture: bool) -> Move {
        debug_assert!(piece as u8 >= 1 && piece as u8 <= 4);
        let base = if capture {
            flag::PROMOTION_CAPTURE
        } else {
            flag::PROMOTION
        };
        Move::new(from, to, base | (piece as u16 - 1))
    }

    #[inline(always)]
    pub const fn from(self) -> Square {
        Square::from_index_masked((self.0 & 63) as u8)
    }

    #[inline(always)]
    pub const fn to(self) -> Square {
        Square::from_index_masked((self.0 >> 6 & 63) as u8)
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        self.flags() & flag::CAPTURE != 0
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        self.flags() & flag::PROMOTION != 0
    }

    #[inline(always)]
    pub const fn is_en_passant(self) -> bool {
        self.flags() == flag::EN_PASSANT
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        self.flags() == flag::CASTLE
    }

    #[inline(always)]
    pub const fn is_double_push(self) -> bool {
        self.flags() == flag::DOUBLE_PUSH
    }

    #[inline(always)]
    pub const fn promotion(self) -> Option<PieceType> {
        if self.is_promotion() {
            Some(PROMOTION_PIECES[(self.flags() & 3) as usize])
        } else {
            None
        }
    }

    /// Destination square of the king for a castling move.
    #[inline(always)]
    pub const fn castle_king_destination(self) -> Square {
        debug_assert!(self.is_castle());
        let file = if self.to().file() > self.from().file() {
            6
        } else {
            2
        };
        Square::new(file, self.from().rank())
    }

    /// UCI notation. Castling is written king-to-destination in standard
    /// chess (`e1g1`) and king-takes-rook in Chess960 (`e1h1`).
    pub const fn uci(self, chess960: bool) -> UciMove {
        UciMove { mv: self, chess960 }
    }

    #[inline(always)]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Inverse of [`Move::raw`]. Any value decodes to some move, but it is
    /// only legal if it appears in the position's legal move list.
    #[inline(always)]
    pub const fn from_raw(raw: u16) -> Move {
        Move(raw)
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Move({}, flags={:#x})", self.uci(true), self.flags())
    }
}

/// Allocation-free UCI formatter, see [`Move::uci`].
#[derive(Clone, Copy, Debug)]
pub struct UciMove {
    mv: Move,
    chess960: bool,
}

impl fmt::Display for UciMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mv = self.mv;
        if mv.is_null() {
            return f.write_str("0000");
        }
        let to = if mv.is_castle() && !self.chess960 {
            mv.castle_king_destination()
        } else {
            mv.to()
        };
        write!(f, "{}{}", mv.from(), to)?;
        if let Some(piece) = mv.promotion() {
            write!(f, "{}", piece.to_char())?;
        }
        Ok(())
    }
}

/// Upper bound on legal moves in any reachable position is 218.
pub const MAX_MOVES: usize = 256;

pub type MoveList = List<Move, MAX_MOVES>;

/// Fixed-capacity, stack-allocated list.
///
/// The unused rest stays uninitialised: search creates several lists per
/// node, and clearing them would take a noticeable part of its time.
pub struct List<T, const N: usize> {
    items: [MaybeUninit<T>; N],
    /// The first `len` items are initialised.
    len: usize,
}

impl<T: Copy, const N: usize> List<T, N> {
    #[inline(always)]
    pub const fn new() -> List<T, N> {
        List {
            items: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, item: T) {
        self.items[self.len].write(item);
        self.len += 1;
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    #[allow(unsafe_code)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `push` has initialised the first `len` items.
        unsafe { self.items[..self.len].assume_init_ref() }
    }

    #[inline(always)]
    #[allow(unsafe_code)]
    fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `push` has initialised the first `len` items.
        unsafe { self.items[..self.len].assume_init_mut() }
    }
}

impl<T: Copy, const N: usize> Clone for List<T, N> {
    fn clone(&self) -> List<T, N> {
        let mut copy = List::new();
        for &item in self.as_slice() {
            copy.push(item);
        }
        copy
    }
}

impl<T: Copy, const N: usize> Default for List<T, N> {
    fn default() -> List<T, N> {
        List::new()
    }
}

impl<T: Copy, const N: usize> Deref for List<T, N> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> DerefMut for List<T, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + fmt::Debug, const N: usize> fmt::Debug for List<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a List<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_roundtrip() {
        let m = Move::new(Square::E2, Square::E4, flag::DOUBLE_PUSH);
        assert_eq!((m.from(), m.to()), (Square::E2, Square::E4));
        assert!(m.is_double_push() && !m.is_capture() && !m.is_promotion());
        assert_eq!(m.uci(false).to_string(), "e2e4");

        for piece in PROMOTION_PIECES {
            for capture in [false, true] {
                let p = Move::new_promotion(Square::B7, Square::A8, piece, capture);
                assert_eq!(p.promotion(), Some(piece));
                assert_eq!(p.is_capture(), capture);
            }
        }
        assert_eq!(
            Move::new_promotion(Square::B7, Square::A8, PieceType::Queen, true)
                .uci(false)
                .to_string(),
            "b7a8q"
        );

        let ep = Move::new(Square::E5, Square::D6, flag::EN_PASSANT);
        assert!(ep.is_en_passant() && ep.is_capture());

        let castle = Move::new(Square::E1, Square::H1, flag::CASTLE);
        assert_eq!(castle.uci(false).to_string(), "e1g1");
        assert_eq!(castle.uci(true).to_string(), "e1h1");
        let long = Move::new(Square::E8, Square::A8, flag::CASTLE);
        assert_eq!(long.uci(false).to_string(), "e8c8");
    }
}
