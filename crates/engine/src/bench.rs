//! Fixed perft benchmark: a reproducible speed measurement for move
//! generation and make-move. Fails loudly if any count is wrong.

use std::time::Instant;

use chess_core::perft::perft;
use chess_core::{Position, START_FEN};

const POSITIONS: &[(&str, u32, u64)] = &[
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
pub fn run() -> bool {
    let mut total = 0u64;
    let mut ok = true;
    let start = Instant::now();
    for &(fen, depth, expected) in POSITIONS {
        let pos = Position::from_fen(fen).expect("bench FENs are valid");
        let t = Instant::now();
        let nodes = perft(&pos, depth);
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
