//! Correction history: learns during the search how far the static
//! evaluation is off for a given pawn structure.
//!
//! Positions with the same pawns tend to be misjudged in the same way. The
//! difference between search result and evaluation is averaged per
//! structure and added to later evaluations.

use chess_core::{Color, PieceType, Position};

use crate::score::{MATE_BOUND, Score};

const INDEX_BITS: u32 = 14;
/// Entries are stored in fractions of a centipawn.
const GRAIN: i32 = 16;
/// Bound of the entries, i.e. at most 64 centipawns of correction.
const LIMIT: i32 = 64 * GRAIN;

pub(crate) struct Correction(Box<[[i16; 1 << INDEX_BITS]; 2]>);

impl Correction {
    pub(crate) fn new() -> Correction {
        Correction(Box::new([[0; 1 << INDEX_BITS]; 2]))
    }

    /// `eval` of `pos` with the learned correction.
    pub(crate) fn apply(&self, pos: &Position, eval: Score) -> Score {
        let entry = self.0[pos.side_to_move().index()][pawn_index(pos)];
        (eval + i32::from(entry) / GRAIN).clamp(1 - MATE_BOUND, MATE_BOUND - 1)
    }

    /// Learns that a search of `depth` found `error` more than evaluated.
    pub(crate) fn update(&mut self, pos: &Position, error: Score, depth: i32) {
        let entry = &mut self.0[pos.side_to_move().index()][pawn_index(pos)];
        let bonus = (error * depth * GRAIN / 128).clamp(-LIMIT / 4, LIMIT / 4);
        let value = i32::from(*entry);
        *entry = (value + bonus - value * bonus.abs() / LIMIT) as i16;
    }
}

fn pawn_index(pos: &Position) -> usize {
    let pawns = |color| pos.pieces_of(color, PieceType::Pawn).0;
    let hash = pawns(Color::White).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pawns(Color::Black)
            .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            .rotate_left(32);
    (hash.wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> (64 - INDEX_BITS)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_the_error_within_bounds_per_structure_and_side() {
        let pos = Position::startpos();
        let mut correction = Correction::new();
        assert_eq!(correction.apply(&pos, 20), 20);
        for _ in 0..1_000 {
            correction.update(&pos, 200, 8);
        }
        let corrected = correction.apply(&pos, 20);
        assert!((60..=84).contains(&corrected), "{corrected}");

        let mut other = pos;
        other.make_move(pos.parse_uci_move("e2e4", false).unwrap());
        assert_eq!(correction.apply(&other, 20), 20);
    }
}
