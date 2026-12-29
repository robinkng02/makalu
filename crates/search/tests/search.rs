//! Behavioural tests: mates, draws, tactics and limit handling.

use std::sync::atomic::AtomicBool;

use chess_core::movegen::legal_moves;
use chess_core::{Move, Position, START_FEN};
use search::score::{DRAW, MATE, is_mate};
use search::{Memory, SearchLimits, SearchResult, TranspositionTable, search};

fn run(pos: &Position, history: &[u64], limits: &SearchLimits) -> SearchResult {
    search(
        pos,
        history,
        limits,
        &AtomicBool::new(false),
        &TranspositionTable::new(1),
        &mut Memory::new(),
        &mut [],
        |_| {},
    )
}

fn run_fen(fen: &str, depth: u32) -> SearchResult {
    let limits = SearchLimits {
        depth: Some(depth),
        ..Default::default()
    };
    run(&Position::from_fen(fen).unwrap(), &[], &limits)
}

fn uci(mv: Move) -> String {
    mv.uci(false).to_string()
}

#[test]
fn finds_mate_in_one() {
    // Back-rank mate: Ra8#.
    let r = run_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 3);
    assert_eq!(uci(r.best_move), "a1a8");
    assert_eq!(r.score, MATE - 1);
}

#[test]
fn finds_mate_in_two() {
    // Rook roller, two solutions: 1. Rb7 (or Ra7) Kg8 2. Ra8# (Rb8#).
    // Deeper than four plies, as reductions may delay the quiet key move.
    let r = run_fen("7k/8/8/8/8/8/1R6/R5K1 w - - 0 1", 12);
    assert!(["b2b7", "a1a7"].contains(&uci(r.best_move).as_str()));
    assert_eq!(r.score, MATE - 3);
}

#[test]
fn reports_being_mated() {
    let r = run_fen("7k/8/8/8/8/8/5PPP/r5K1 w - - 0 1", 2);
    assert_eq!(r.best_move, Move::NULL);
    assert_eq!(r.score, -MATE);
}

#[test]
fn stalemate_is_draw() {
    let r = run_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 2);
    assert_eq!(r.best_move, Move::NULL);
    assert_eq!(r.score, DRAW);
}

#[test]
fn contempt_counts_a_draw_against_the_side_to_move() {
    // The fifty-move rule draws after any move here.
    let pos = Position::from_fen("7k/8/8/8/8/8/8/KQ6 w - - 99 80").unwrap();
    let limits = SearchLimits {
        depth: Some(4),
        contempt: 20,
        ..Default::default()
    };
    assert_eq!(run(&pos, &[], &limits).score, -20);
}

#[test]
fn wins_hanging_queen() {
    let r = run_fen("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", 2);
    assert_eq!(uci(r.best_move), "d2d5");
}

#[test]
fn quiescence_sees_recapture() {
    // Rxd5 exd5 loses the rook for a pawn; depth 1 relies on quiescence.
    let r = run_fen("4k3/8/4p3/3p4/8/8/3R4/4K3 w - - 0 1", 1);
    assert_ne!(uci(r.best_move), "d2d5");
}

#[test]
fn repetition_of_game_position_is_draw() {
    // White is a queen down; returning to a position from the game history
    // must be scored as a draw.
    let start = Position::from_fen("6k1/5ppp/8/8/8/8/q4PPP/6K1 w - - 10 40").unwrap();
    let mut pos = start;
    let mut history = Vec::new();
    for text in ["g1h1", "a2b2", "h1g1", "b2a2"] {
        history.push(pos.hash());
        pos.make_move(pos.parse_uci_move(text, false).unwrap());
    }
    assert_eq!(pos.hash(), start.hash());

    let limits = SearchLimits {
        depth: Some(1),
        ..Default::default()
    };
    assert!(run(&pos, &[], &limits).score < -100);
    assert_eq!(run(&pos, &history, &limits).score, DRAW);
}

#[test]
fn node_limit_is_respected_and_deterministic() {
    let limits = SearchLimits {
        nodes: Some(20_000),
        ..Default::default()
    };
    let pos = Position::startpos();
    let a = run(&pos, &[], &limits);
    let b = run(&pos, &[], &limits);
    assert!(a.nodes <= 20_000, "{}", a.nodes);
    assert_eq!(
        (a.best_move, a.score, a.depth),
        (b.best_move, b.score, b.depth)
    );
}

#[test]
fn stop_flag_aborts_and_still_returns_a_legal_move() {
    let pos = Position::startpos();
    let r = search(
        &pos,
        &[],
        &SearchLimits::default(),
        &AtomicBool::new(true),
        &TranspositionTable::new(1),
        &mut Memory::new(),
        &mut [],
        |_| {},
    );
    assert!(legal_moves(&pos).contains(&r.best_move));
    assert!(!is_mate(r.score));
}

#[test]
fn reports_each_iteration_with_a_legal_pv() {
    let root = Position::from_fen(START_FEN).unwrap();
    let mut depths = Vec::new();
    let limits = SearchLimits {
        depth: Some(4),
        ..Default::default()
    };
    search(
        &root,
        &[],
        &limits,
        &AtomicBool::new(false),
        &TranspositionTable::new(1),
        &mut Memory::new(),
        &mut [],
        |info| {
            let mut pos = root;
            for &mv in info.pv {
                assert!(
                    legal_moves(&pos).contains(&mv),
                    "illegal pv move {}",
                    uci(mv)
                );
                pos.make_move(mv);
            }
            assert!(!info.pv.is_empty());
            depths.push(info.depth);
        },
    );
    assert_eq!(depths, [1, 2, 3, 4]);
}

#[test]
fn helper_threads_find_the_same_mate_and_stop_with_the_search() {
    let mut helpers = [Memory::new(), Memory::new(), Memory::new()];
    let r = search(
        &Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap(),
        &[],
        &SearchLimits {
            depth: Some(8),
            ..Default::default()
        },
        &AtomicBool::new(false),
        &TranspositionTable::new(1),
        &mut Memory::new(),
        &mut helpers,
        |_| {},
    );
    assert_eq!(r.best_move.uci(false).to_string(), "a1a8");
    assert_eq!(r.score, MATE - 1);
}

#[test]
fn several_lines_differ_in_their_first_move_and_come_best_first() {
    let pos = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
    let limits = |multi_pv| SearchLimits {
        depth: Some(5),
        multi_pv,
        ..Default::default()
    };
    let mut lines = Vec::new();
    let result = search(
        &pos,
        &[],
        &limits(3),
        &AtomicBool::new(false),
        &TranspositionTable::new(1),
        &mut Memory::new(),
        &mut [],
        |info| {
            if info.depth == 5 {
                lines.push((info.rank, info.score, info.pv[0]));
            }
        },
    );
    let ranks: Vec<_> = lines.iter().map(|line| line.0).collect();
    assert_eq!(ranks, [Some(1), Some(2), Some(3)]);
    assert!(lines.is_sorted_by(|a, b| a.1 >= b.1 && a.2 != b.2));
    assert_eq!((result.score, result.best_move), (lines[0].1, lines[0].2));
    assert_eq!(result.score, MATE - 1);
    assert!(!is_mate(lines[1].1));
    // More lines than moves are no problem.
    run(&pos, &[], &limits(500));
}

#[test]
fn only_the_wanted_moves_are_searched_and_the_table_does_not_learn_it() {
    let pos = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
    let wanted = ["a1a2", "g1f1"].map(|text| pos.parse_uci_move(text, false).unwrap());
    let limits = SearchLimits {
        depth: Some(5),
        search_moves: wanted.to_vec(),
        ..Default::default()
    };
    let tt = TranspositionTable::new(1);
    let stop = AtomicBool::new(false);
    let result = search(
        &pos,
        &[],
        &limits,
        &stop,
        &tt,
        &mut Memory::new(),
        &mut [],
        |_| {},
    );
    assert!(wanted.contains(&result.best_move));
    assert!(tt.probe(pos.hash(), 0).is_none());
}
