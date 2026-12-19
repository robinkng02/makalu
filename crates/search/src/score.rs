//! Search scores in centipawns, from the side to move's point of view.
//!
//! Mate scores are encoded relative to the root: being mated at ply `p`
//! scores `-MATE + p`, so shorter mates are preferred automatically.

use std::fmt;

pub type Score = i32;

pub const DRAW: Score = 0;
pub const MATE: Score = 32_000;
/// Strictly greater than every reachable score; used as the search window bound.
pub const INFINITY: Score = MATE + 1;
/// Maximum search ply (bounds recursion and the PV table).
pub const MAX_PLY: usize = 128;
/// Scores beyond this magnitude are mate scores.
pub const MATE_BOUND: Score = MATE - MAX_PLY as Score;

#[inline(always)]
pub const fn mated_in(ply: usize) -> Score {
    -MATE + ply as Score
}

#[inline(always)]
pub const fn is_mate(score: Score) -> bool {
    score.abs() >= MATE_BOUND
}

/// Formats a score as the UCI `score` argument (`cp 34` / `mate -3`).
pub const fn uci(score: Score) -> UciScore {
    UciScore(score)
}

#[derive(Clone, Copy, Debug)]
pub struct UciScore(Score);

impl fmt::Display for UciScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.0;
        if !is_mate(s) {
            write!(f, "cp {s}")
        } else if s > 0 {
            // Mate in n moves (not plies) for the side to move.
            write!(f, "mate {}", (MATE - s + 1) / 2)
        } else {
            write!(f, "mate -{}", (MATE + s) / 2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uci_formatting() {
        assert_eq!(uci(37).to_string(), "cp 37");
        assert_eq!(uci(-MATE + 2).to_string(), "mate -1");
        assert_eq!(uci(MATE - 1).to_string(), "mate 1");
        assert_eq!(uci(MATE - 3).to_string(), "mate 2");
    }
}
