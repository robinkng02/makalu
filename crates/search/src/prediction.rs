//! Predicts the evaluation of a position from that of its parent, the way a
//! processor predicts values it has not loaded yet.
//!
//! A move changes the evaluation by an amount that is typical for the piece,
//! its destination and what it takes. The typical change and its spread are
//! learned during the search. Where even a cautious prediction lies above the
//! bound that matters, the network need not be asked.

use chess_core::{Move, Position};

use crate::ordering::{PIECE_SQUARES, moved_piece, piece_square};
use crate::score::Score;

/// What a move takes (six piece types or nothing), and whether it promotes.
const KINDS: usize = 16;
/// Null moves share one more entry.
const ENTRIES: usize = PIECE_SQUARES * KINDS + 1;
pub(crate) const NULL: usize = ENTRIES - 1;

/// Fractions of a centipawn in an entry.
const GRAIN: i32 = 8;
/// An entry moves towards each new value by one part in this many.
const RATE: i32 = 32;
/// Changes beyond this are cut off, so that they fit the entry.
const MAX_CHANGE: i32 = 2_000;
/// Spread of an entry without experience; prevents any prediction.
const UNKNOWN: i16 = i16::MAX;

#[derive(Clone, Copy)]
struct Entry {
    change: i16,
    /// Mean distance of the changes from `change`.
    spread: i16,
}

pub(crate) struct Prediction(Box<[Entry]>);

impl Prediction {
    pub(crate) fn new() -> Prediction {
        let entry = Entry {
            change: 0,
            spread: UNKNOWN,
        };
        Prediction(vec![entry; ENTRIES].into_boxed_slice())
    }

    /// Evaluation that a position reached by `arrival` hardly ever falls
    /// short of, if its parent is worth `parent` to the opponent.
    #[inline(always)]
    pub(crate) fn at_least(&self, arrival: usize, parent: Score, caution: i32) -> Score {
        let entry = self.0[arrival];
        -parent + (i32::from(entry.change) - caution * i32::from(entry.spread)) / GRAIN
    }

    /// Learns the evaluation `eval` of such a position.
    #[inline(always)]
    pub(crate) fn learn(&mut self, arrival: usize, parent: Score, eval: Score) {
        let entry = &mut self.0[arrival];
        let change = (eval + parent).clamp(-MAX_CHANGE, MAX_CHANGE) * GRAIN;
        let error = change - i32::from(entry.change);
        entry.change += (error / RATE) as i16;
        let spread = i32::from(entry.spread);
        entry.spread = (spread + (error.abs() - spread) / RATE) as i16;
    }
}

/// Entry of the move `mv` in `pos`.
#[inline(always)]
pub(crate) fn arrival(pos: &Position, mv: Move) -> usize {
    let victim = pos.piece_on(mv.to()).map_or(6, |p| p.piece_type().index());
    let kind = victim + 8 * usize::from(mv.is_promotion());
    piece_square(moved_piece(pos, mv), mv.to()) * KINDS + kind
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_change_and_becomes_sure_of_it() {
        let mut prediction = Prediction::new();
        assert!(prediction.at_least(3, -100, 4) < -5_000);
        for _ in 0..1_000 {
            prediction.learn(3, -100, 400);
        }
        assert!((350..=400).contains(&prediction.at_least(3, -100, 4)));
        assert!((-150..=-100).contains(&prediction.at_least(3, 400, 4)));
        for i in 0..1_000 {
            prediction.learn(3, -100, 400 + i % 2 * 100);
        }
        assert!(prediction.at_least(3, -100, 4) < 300);
    }
}
