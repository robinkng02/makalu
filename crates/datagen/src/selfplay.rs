//! Self-play: one game from a randomised opening to its labelled positions.

use std::sync::atomic::AtomicBool;

use chess_core::movegen::legal_moves;
use chess_core::{Color, Move, Position};
use search::score::is_mate;
use search::{Memory, SearchLimits, TranspositionTable};

use crate::record::{Outcome, RECORD_SIZE, encode};
use crate::rng::Rng;

/// Random plies before the engine takes over, from the start position and from
/// a given one. One more is played in half of the games, so both colours get
/// to play the first real move.
const MIN_RANDOM_PLIES: u64 = 8;
/// Enough to tell games from the same position apart.
const MIN_RANDOM_PLIES_FROM_GIVEN: u64 = 1;
/// Openings the engine already considers decided teach little.
const MAX_OPENING_SCORE: i32 = 300;
/// A game is decided once the score stays beyond this for some plies.
const WIN_SCORE: i32 = 1_500;
const WIN_PLIES: u32 = 4;
/// Safety net; such games are drawn in practice.
const MAX_GAME_PLIES: usize = 400;

/// Plays game number `seed` and returns its encoded training positions. It
/// starts near one of `openings`, or near the start position if there are none.
/// The result depends only on `seed`, `nodes` and `openings`.
pub fn play_game(
    seed: u64,
    nodes: u64,
    openings: &[Position],
    tt: &TranspositionTable,
) -> Vec<[u8; RECORD_SIZE]> {
    let mut rng = Rng::new(seed);
    tt.clear();
    let mut memory = Memory::new();
    loop {
        if let Some((pos, history)) = random_opening(&mut rng, openings)
            && let Some(records) = play_from(pos, history, nodes, tt, &mut memory)
        {
            return records;
        }
    }
}

fn random_opening(rng: &mut Rng, openings: &[Position]) -> Option<(Position, Vec<u64>)> {
    let (mut pos, min_plies) = if openings.is_empty() {
        (Position::startpos(), MIN_RANDOM_PLIES)
    } else {
        let pick = rng.below(openings.len() as u64) as usize;
        (openings[pick], MIN_RANDOM_PLIES_FROM_GIVEN)
    };
    let mut history = Vec::with_capacity(MAX_GAME_PLIES);
    for _ in 0..min_plies + rng.below(2) {
        let moves = legal_moves(&pos);
        if moves.is_empty() {
            return None;
        }
        history.push(pos.hash());
        pos.make_move(moves[rng.below(moves.len() as u64) as usize]);
    }
    Some((pos, history))
}

/// `None` if the opening is unbalanced.
fn play_from(
    mut pos: Position,
    mut history: Vec<u64>,
    nodes: u64,
    tt: &TranspositionTable,
    memory: &mut Memory,
) -> Option<Vec<[u8; RECORD_SIZE]>> {
    let limits = SearchLimits {
        nodes: Some(nodes),
        ..Default::default()
    };
    let stop = AtomicBool::new(false);
    // The outcome is only known at the end of the game.
    let mut samples: Vec<(Position, i16, u16)> = Vec::new();
    let opening_plies = history.len();
    let mut decided_plies = 0;

    let white_outcome = loop {
        if let Some(outcome) = game_over(&pos, &history) {
            break outcome;
        }
        let result = search::search(&pos, &history, &limits, &stop, tt, memory, &mut [], |_| {});
        let (mv, score) = (result.best_move, result.score);
        if history.len() == opening_plies && score.abs() > MAX_OPENING_SCORE {
            return None;
        }

        decided_plies = if score.abs() >= WIN_SCORE {
            decided_plies + 1
        } else {
            0
        };
        if is_mate(score) || decided_plies >= WIN_PLIES {
            let relative = if score > 0 {
                Outcome::Win
            } else {
                Outcome::Loss
            };
            break from_white(relative, pos.side_to_move());
        }

        if is_quiet(&pos, mv) {
            // Not a mate score, so it fits.
            samples.push((pos, score as i16, history.len() as u16));
        }
        history.push(pos.hash());
        pos.make_move(mv);
    };

    let records = samples
        .iter()
        .map(|(pos, score, ply)| {
            let outcome = from_white(white_outcome, pos.side_to_move());
            encode(pos, *score, outcome, *ply)
        })
        .collect();
    Some(records)
}

/// The network is a static evaluation; positions in the middle of a tactical
/// sequence are resolved by the quiescence search and would only add noise.
pub fn is_quiet(pos: &Position, best: Move) -> bool {
    !pos.in_check() && !best.is_capture() && !best.is_promotion()
}

/// The result from White's point of view if the game has ended.
fn game_over(pos: &Position, history: &[u64]) -> Option<Outcome> {
    if legal_moves(pos).is_empty() {
        let outcome = if pos.in_check() {
            from_white(Outcome::Loss, pos.side_to_move())
        } else {
            Outcome::Draw
        };
        return Some(outcome);
    }
    let repetitions = history
        .iter()
        .rev()
        .take(usize::from(pos.halfmove_clock()))
        .filter(|&&hash| hash == pos.hash())
        .count();
    let draw = repetitions >= 2
        || pos.halfmove_clock() >= 100
        || pos.is_insufficient_material()
        || history.len() >= MAX_GAME_PLIES;
    draw.then_some(Outcome::Draw)
}

/// Converts between `side`'s and White's point of view (in both directions).
fn from_white(outcome: Outcome, side: Color) -> Outcome {
    match side {
        Color::White => outcome,
        Color::Black => outcome.flipped(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn games_are_reproducible_and_distinct() {
        let tt = TranspositionTable::new(1);
        let first = play_game(1, 200, &[], &tt);
        assert!(!first.is_empty());
        assert_ne!(play_game(2, 200, &[], &tt), first);
        assert_eq!(play_game(1, 200, &[], &tt), first);
    }

    #[test]
    fn games_start_near_the_given_positions() {
        // No mate or stalemate within two plies.
        let given = Position::from_fen("4r1k1/5pp1/7p/8/8/7P/5PP1/4R1K1 w - - 0 1").unwrap();
        let mut rng = Rng::new(1);
        for _ in 0..20 {
            let (pos, history) = random_opening(&mut rng, &[given]).unwrap();
            assert_eq!(history[0], given.hash());
            assert!((1..=2).contains(&history.len()));
            assert_ne!(pos.hash(), given.hash());
        }
        let tt = TranspositionTable::new(1);
        assert_ne!(
            play_game(1, 200, &[given], &tt),
            play_game(2, 200, &[given], &tt)
        );
    }

    #[test]
    fn game_end_is_detected() {
        let over = |fen: &str| game_over(&Position::from_fen(fen).unwrap(), &[]);
        // White is checkmated, stalemate, bare kings, 50-move rule, ongoing.
        assert_eq!(
            over("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),
            Some(Outcome::Loss)
        );
        assert_eq!(over("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), Some(Outcome::Draw));
        assert_eq!(over("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), Some(Outcome::Draw));
        assert_eq!(
            over("4k3/8/8/8/8/8/8/R3K3 w - - 100 90"),
            Some(Outcome::Draw)
        );
        assert_eq!(over("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"), None);
    }

    #[test]
    fn threefold_repetition_is_a_draw() {
        let mut pos = Position::startpos();
        let mut history = Vec::new();
        for round in 0..2 {
            assert_eq!(game_over(&pos, &history), None, "round {round}");
            for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
                history.push(pos.hash());
                pos.make_move(pos.parse_uci_move(uci, false).unwrap());
            }
        }
        assert_eq!(game_over(&pos, &history), Some(Outcome::Draw));
    }
}
