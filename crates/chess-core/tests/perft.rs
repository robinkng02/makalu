//! Perft regression suite against published reference counts.
//!
//! `cargo test` runs shallow depths (debug build, invariants checked at every
//! node). The full depths run in release mode:
//! `cargo test --release -p chess-core -- --ignored`

use chess_core::movegen::{is_legal, legal_moves};
use chess_core::perft::perft;
use chess_core::{Move, Position, START_FEN};

/// (FEN, [nodes at depth 1, 2, ...])
const SUITE: &[(&str, &[u64])] = &[
    // Standard positions (Chess Programming Wiki).
    (
        START_FEN,
        &[20, 400, 8_902, 197_281, 4_865_609, 119_060_324],
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2_039, 97_862, 4_085_603, 193_690_690],
    ),
    (
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[14, 191, 2_812, 43_238, 674_624, 11_030_083],
    ),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[6, 264, 9_467, 422_333, 15_833_292],
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1_486, 62_379, 2_103_487, 89_941_194],
    ),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2_079, 89_890, 3_894_594, 164_075_551],
    ),
    // Chess960 (Shredder-FEN castling).
    (
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        &[21, 528, 12_189, 326_672, 8_146_062],
    ),
    (
        "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
        &[21, 807, 18_002, 667_366, 16_253_601],
    ),
    (
        "b1q1rrkb/pppppppp/3nn3/8/P7/1PPP4/4PPPP/BQNNRKRB w GE - 1 9",
        &[20, 479, 10_471, 273_318, 6_417_013],
    ),
];

/// Edge cases (en-passant pins, castling into/with check, promotions).
const EDGE_CASES: &[(&str, u32, u64)] = &[
    ("3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1_134_888),
    ("8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1_015_133),
    ("8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1_440_467),
    ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661_072),
    ("3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803_711),
    ("r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1_274_206),
    ("r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1_720_476),
    ("2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3_821_001),
    ("8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1_004_658),
    ("4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217_342),
    ("8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92_683),
    ("K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2_217),
    ("8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567_584),
    ("8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23_527),
];

/// Node budget per entry for the fast (debug) run.
const FAST_LIMIT: u64 = 1_500_000;

fn check(fen: &str, depth: u32, expected: u64) {
    let pos = Position::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
    assert_eq!(perft(&pos, depth), expected, "perft({depth}) of {fen}");
}

#[test]
fn suite_fast() {
    for &(fen, counts) in SUITE {
        for (i, &nodes) in counts.iter().enumerate().filter(|(_, n)| **n <= FAST_LIMIT) {
            check(fen, i as u32 + 1, nodes);
        }
    }
}

#[test]
fn edge_cases_fast() {
    for &(fen, depth, nodes) in EDGE_CASES {
        if nodes <= FAST_LIMIT {
            check(fen, depth, nodes);
        } else {
            // No reference count one ply shallower: still exercises the
            // invariant checks that debug builds run at every node.
            perft(&Position::from_fen(fen).unwrap(), depth - 1);
        }
    }
}

#[test]
#[ignore = "deep perft: run with --release -- --ignored"]
fn suite_full() {
    for &(fen, counts) in SUITE {
        for (i, &nodes) in counts.iter().enumerate() {
            check(fen, i as u32 + 1, nodes);
        }
    }
    for &(fen, depth, nodes) in EDGE_CASES {
        check(fen, depth, nodes);
    }
}

/// Every generated move must keep the position consistent, and the
/// incremental hash must equal a from-scratch recomputation.
#[test]
fn hash_and_invariants_along_tree() {
    fn walk(pos: &Position, depth: u32) {
        assert_eq!(pos.check_invariants(), Ok(()), "{pos:?}");
        // Round-trip through FEN must reproduce the same position hash.
        let reparsed = Position::from_fen(&pos.to_fen()).unwrap();
        assert_eq!(reparsed.hash(), pos.hash(), "{pos:?}");
        if depth == 0 {
            return;
        }
        for &mv in legal_moves(pos).iter() {
            let mut child = *pos;
            child.make_move(mv);
            walk(&child, depth - 1);
        }
    }
    for &(fen, _) in SUITE {
        walk(&Position::from_fen(fen).unwrap(), 3);
    }
}

/// Compares `is_legal` with the generator for every bit pattern, on `pos` and
/// on some of the positions reached from it.
fn check_legality(pos: &Position, depth: u32) {
    let legal = legal_moves(pos);
    for raw in 0..=u16::MAX {
        let mv = Move::from_raw(raw);
        assert_eq!(is_legal(pos, mv), legal.contains(&mv), "{mv:?} in {pos}");
    }
    if depth > 0 {
        for &mv in legal.iter().step_by(5) {
            let mut child = *pos;
            child.make_move(mv);
            check_legality(&child, depth - 1);
        }
    }
}

#[test]
fn single_legality_checks_match_the_generator() {
    for (fen, _) in SUITE {
        check_legality(&Position::from_fen(fen).unwrap(), 2);
    }
}
