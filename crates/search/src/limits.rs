//! Search limits and time allocation.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use chess_core::{Color, Move};

/// Constraints from the `go` command. Unset fields impose no limit.
#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub movetime: Option<Duration>,
    /// Remaining clock time, indexed by colour.
    pub time: [Option<Duration>; 2],
    pub increment: [Duration; 2],
    pub moves_to_go: Option<u32>,
    pub infinite: bool,
    /// While this is set, the opponent is still thinking about the move that
    /// led to the position, and no time limit applies. Once it is cleared, the
    /// time spent so far counts as thinking time.
    pub pondering: Option<Arc<AtomicBool>>,
    /// Safety margin for communication and process latency.
    pub move_overhead: Duration,
    /// How much worse than equal a draw counts for the side to move at the
    /// root, in centipawns. Zero searches draws as equal.
    pub contempt: i32,
    /// The only moves to consider at the root; empty for all of them.
    pub search_moves: Vec<Move>,
    /// How many of the best moves get a line and a score of their own. Zero
    /// counts as one. Every further line costs about one more search.
    pub multi_pv: usize,
}

/// Time budget relative to the search start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Deadlines {
    /// Do not start a new iteration after this.
    pub soft: Option<Duration>,
    /// Abort the running iteration after this.
    pub hard: Option<Duration>,
}

/// Moves assumed to remain in sudden-death time controls.
const DEFAULT_MOVES_TO_GO: u32 = 30;

impl SearchLimits {
    pub(crate) fn deadlines(&self, side: Color) -> Deadlines {
        if self.infinite {
            return Deadlines::default();
        }
        if let Some(movetime) = self.movetime {
            let t = movetime.saturating_sub(self.move_overhead);
            return Deadlines {
                soft: Some(t),
                hard: Some(t),
            };
        }
        let Some(remaining) = self.time[side.index()] else {
            return Deadlines::default();
        };
        let available = remaining.saturating_sub(self.move_overhead);
        let moves_to_go = self.moves_to_go.unwrap_or(DEFAULT_MOVES_TO_GO).max(1);
        let increment = self.increment[side.index()];

        // Planned time for this move. An iteration usually costs more than
        // all previous ones together, so a new one only starts while at most
        // half of the target is spent. The hard cap keeps half the clock in
        // reserve, so latency cannot flag a nearly empty clock.
        let target = (available / moves_to_go + increment * 3 / 4).min(available / 2);
        let soft = target / 2;
        let hard = (target * 2).min(available / 2);
        Deadlines {
            soft: Some(soft),
            hard: Some(hard),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn movetime_is_exact_minus_overhead() {
        let limits = SearchLimits {
            movetime: Some(MS(1000)),
            move_overhead: MS(10),
            ..Default::default()
        };
        assert_eq!(limits.deadlines(Color::White).hard, Some(MS(990)));
    }

    #[test]
    fn clock_budget_never_exceeds_remaining_time() {
        for remaining in [5, 50, 1_000, 60_000] {
            let limits = SearchLimits {
                time: [Some(MS(remaining)), None],
                increment: [MS(2_000), MS(0)],
                move_overhead: MS(10),
                ..Default::default()
            };
            let d = limits.deadlines(Color::White);
            let (soft, hard) = (d.soft.unwrap(), d.hard.unwrap());
            assert!(
                soft <= hard && hard <= MS(remaining) / 2,
                "{remaining}: {d:?}"
            );
        }
    }

    #[test]
    fn no_clock_means_no_deadline() {
        let limits = SearchLimits {
            depth: Some(5),
            ..Default::default()
        };
        assert_eq!(limits.deadlines(Color::Black), Deadlines::default());
    }
}
