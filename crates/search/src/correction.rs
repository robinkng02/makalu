//! Correction history: learns during the search how far the static
//! evaluation is off for a given pawn structure and piece placement.
//!
//! Positions with the same pawns, or with the same pieces of one colour,
//! tend to be misjudged in the same way, and so do positions after the same
//! two moves. The difference between search result and evaluation is averaged
//! for each of these features and added to later evaluations.

use chess_core::{Color, PieceType, Position};

use crate::ordering::PIECE_SQUARES;
use crate::params;
use crate::score::{MATE_BOUND, Score};
use crate::tt::prefetch;

const INDEX_BITS: u32 = 14;
/// Entries are stored in fractions of a centipawn.
const GRAIN: i32 = 16;
/// Bound of the entries, i.e. at most 64 centipawns of correction.
const LIMIT: i32 = 64 * GRAIN;

/// Pawns, White's pieces, Black's pieces.
const FEATURES: usize = 3;

/// Indexed by feature, side to move and hash of the feature.
pub(crate) struct Correction {
    features: Box<[[[i16; 1 << INDEX_BITS]; 2]; FEATURES]>,
    /// By (piece, destination) of the last two moves.
    moves: Box<[i16]>,
}

/// Where the corrections of a position are stored.
pub(crate) struct Places {
    side: usize,
    features: [usize; FEATURES],
    moves: Option<usize>,
}

impl Correction {
    pub(crate) fn new() -> Correction {
        Correction {
            features: Box::new([[[0; 1 << INDEX_BITS]; 2]; FEATURES]),
            moves: vec![0; PIECE_SQUARES * PIECE_SQUARES].into_boxed_slice(),
        }
    }

    /// Finds the corrections of `pos` and starts loading them. `moves` is the
    /// index of the last two moves, if both are known.
    #[inline(always)]
    pub(crate) fn locate(&self, pos: &Position, moves: Option<usize>) -> Places {
        let side = pos.side_to_move().index();
        let features = indices(pos);
        for (table, index) in self.features.iter().zip(features) {
            prefetch(&table[side][index]);
        }
        if let Some(index) = moves {
            prefetch(&self.moves[index]);
        }
        Places {
            side,
            features,
            moves,
        }
    }

    /// `eval` with the learned corrections at `places`.
    #[inline(always)]
    pub(crate) fn apply(&self, places: &Places, eval: Score) -> Score {
        let by_moves = (places.moves).map_or(0, |index| i32::from(self.moves[index]));
        let by_features: i32 = self
            .features
            .iter()
            .zip(places.features)
            .map(|(table, index)| i32::from(table[places.side][index]))
            .sum();
        let sum = by_features + by_moves;
        (eval + sum * params::correction_weight() / (100 * GRAIN))
            .clamp(1 - MATE_BOUND, MATE_BOUND - 1)
    }

    /// Learns that a search of `depth` found `error` more than evaluated.
    pub(crate) fn update(
        &mut self,
        pos: &Position,
        moves: Option<usize>,
        error: Score,
        depth: i32,
    ) {
        let side = pos.side_to_move().index();
        let bonus =
            (error * depth * GRAIN / params::correction_rate()).clamp(-LIMIT / 4, LIMIT / 4);
        let learn = |entry: &mut i16| {
            let value = i32::from(*entry);
            *entry = (value + bonus - value * bonus.abs() / LIMIT) as i16;
        };
        for (table, index) in self.features.iter_mut().zip(indices(pos)) {
            learn(&mut table[side][index]);
        }
        if let Some(index) = moves {
            learn(&mut self.moves[index]);
        }
    }
}

/// Table index of each feature of `pos`.
fn indices(pos: &Position) -> [usize; FEATURES] {
    let pawns = Color::ALL.map(|color| pos.pieces_of(color, PieceType::Pawn).0);
    let pieces = |color| {
        [
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ]
        .map(|piece| pos.pieces_of(color, piece).0)
    };
    [
        index(&pawns),
        index(&pieces(Color::White)),
        index(&pieces(Color::Black)),
    ]
}

fn index(boards: &[u64]) -> usize {
    let hash = boards.iter().fold(0u64, |hash, &board| {
        (hash.rotate_left(29) ^ board).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
    (hash.wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> (64 - INDEX_BITS)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(correction: &Correction, pos: &Position, moves: Option<usize>) -> Score {
        correction.apply(&correction.locate(pos, moves), 20)
    }

    #[test]
    fn learns_the_error_within_bounds_per_structure_and_side() {
        let pos = Position::startpos();
        let mut correction = Correction::new();
        assert_eq!(apply(&correction, &pos, None), 20);
        for _ in 0..1_000 {
            correction.update(&pos, None, 200, 8);
        }
        let corrected = apply(&correction, &pos, None);
        assert!((140..=212).contains(&corrected), "{corrected}");

        let mut other = pos;
        other.make_move(pos.parse_uci_move("e2e4", false).unwrap());
        assert_eq!(apply(&correction, &other, None), 20);
    }

    #[test]
    fn learns_the_error_after_the_same_moves() {
        let pos = Position::startpos();
        let mut other = pos;
        other.make_move(pos.parse_uci_move("e2e4", false).unwrap());
        let mut correction = Correction::new();
        for _ in 0..1_000 {
            correction.update(&pos, Some(7), 200, 8);
        }
        assert!(apply(&correction, &other, Some(7)) > 40);
        assert_eq!(apply(&correction, &other, Some(8)), 20);
    }
}
