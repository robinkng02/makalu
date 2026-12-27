//! Benchmarks.
//!
//! - `search`: fixed-depth search over a fixed position set. The total node
//!   count is a deterministic fingerprint of the search behaviour (it must
//!   only change when a commit intends to change the search); the speed is
//!   the engine's nps. The last line follows the common `<n> nodes <m> nps`
//!   convention used by test frameworks.
//! - `perft`: move generation speed; fails on any wrong node count.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use chess_core::perft::perft as count_leaves;
use chess_core::{Position, START_FEN};
use search::{SearchLimits, TranspositionTable};

pub const DEFAULT_SEARCH_DEPTH: u32 = 6;

/// Diverse positions: openings, middlegames, endgames, tactics, Chess960.
const SEARCH_POSITIONS: &[&str] = &[
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "rnbqkb1r/pp1p1ppp/4pn2/2p5/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
    "r3r1k1/pp3pbp/1qp1b1p1/2B5/2BP4/Q1n2N2/P4PPP/3R1K1R w - - 0 18",
    "2r3k1/1q1nbppp/r3p3/3pP3/pPpP4/P1Q2N2/2RN1PPP/2R4K b - b3 0 23",
    "r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13",
    "8/8/1p1k4/p2p1p2/P2P1P2/1P1K4/8/8 w - - 0 1",
    "6k1/5p2/6p1/8/7p/8/6PP/6K1 b - - 0 1",
    "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
];

pub fn search(depth: u32) {
    std::thread::Builder::new()
        .stack_size(search::STACK_SIZE)
        .spawn(move || run_search(depth))
        .expect("the system can start a thread")
        .join()
        .expect("the benchmark does not panic");
}

fn run_search(depth: u32) {
    let limits = SearchLimits {
        depth: Some(depth),
        ..Default::default()
    };
    let stop = AtomicBool::new(false);
    let tt = TranspositionTable::new(search::tt::DEFAULT_HASH_MB);
    let mut memory = search::Memory::new();
    let mut nodes = 0u64;
    let start = Instant::now();
    for fen in SEARCH_POSITIONS {
        let pos = Position::from_fen(fen).expect("bench FENs are valid");
        // Fresh tables per position keep the node count deterministic.
        tt.clear();
        memory.clear();
        nodes += search::search(&pos, &[], &limits, &stop, &tt, &mut memory, &mut [], |_| {}).nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{nodes} nodes {} nps",
        (nodes as f64 / secs.max(1e-9)) as u64
    );
}

const PERFT_POSITIONS: &[(&str, u32, u64)] = &[
    (START_FEN, 6, 119_060_324),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        5,
        193_690_690,
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178_633_661),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        5,
        15_833_292,
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        5,
        89_941_194,
    ),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        5,
        164_075_551,
    ),
];

/// Returns `false` if any node count differs from the reference.
pub fn perft() -> bool {
    let mut total = 0u64;
    let mut ok = true;
    let start = Instant::now();
    for &(fen, depth, expected) in PERFT_POSITIONS {
        let pos = Position::from_fen(fen).expect("bench FENs are valid");
        let t = Instant::now();
        let nodes = count_leaves(&pos, depth);
        let secs = t.elapsed().as_secs_f64();
        let status = if nodes == expected { "ok" } else { "MISMATCH" };
        ok &= nodes == expected;
        println!(
            "{status:>8}  depth {depth}  {nodes:>11} nodes  {:>7.0} Mnps  {fen}",
            nodes as f64 / secs / 1e6
        );
        total += nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "\n{total} nodes  {secs:.2} s  {:.0} Mnps",
        total as f64 / secs / 1e6
    );
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_positions_are_valid() {
        for fen in SEARCH_POSITIONS {
            Position::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
        }
    }
}
