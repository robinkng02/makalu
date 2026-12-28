//! Engine binary.
//!
//! - no arguments: UCI on stdin/stdout
//! - `bench [depth]`: fixed-depth search benchmark (node-count fingerprint + nps)
//! - `perftbench`: move generation benchmark, non-zero exit on wrong counts
//! - `datagen <file> <positions> [threads] [seed] [fens]`: self-play training
//!   data, from the positions in the file `fens` (one FEN per line) if given
//! - `rescore <in> <out> <nodes> <threads>`: training data with new scores

mod bench;
mod uci;

use std::process::ExitCode;

use chess_core::Position;

const USAGE: &str = "usage: makalu [bench [depth] | perftbench \
    | datagen <file> <positions> [threads] [seed] [fens] | rescore <in> <out> <nodes> <threads>]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] => match uci::Uci::new(std::io::stdout()).run(std::io::stdin().lock()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("I/O error: {e}");
                ExitCode::FAILURE
            }
        },
        ["bench"] => {
            bench::search(bench::DEFAULT_SEARCH_DEPTH);
            ExitCode::SUCCESS
        }
        ["bench", depth] => match depth.parse() {
            Ok(depth) if depth > 0 => {
                bench::search(depth);
                ExitCode::SUCCESS
            }
            _ => {
                eprintln!("invalid depth '{depth}'; {USAGE}");
                ExitCode::from(2)
            }
        },
        ["perftbench"] => {
            if bench::perft() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        ["datagen", path, positions, threads, seed, fens] => match read_openings(fens) {
            Ok(openings) => generate(path, &[positions, threads, seed], &openings),
            Err(e) => {
                eprintln!("{fens}: {e}");
                ExitCode::FAILURE
            }
        },
        ["datagen", path, numbers @ ..] => generate(path, numbers, &[]),
        ["rescore", input, output, nodes, threads] => match (nodes.parse(), threads.parse()) {
            (Ok(nodes), Ok(threads @ 1..=1024)) => {
                match datagen::rescore(input.as_ref(), output.as_ref(), nodes, threads) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("{input} -> {output}: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            _ => {
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// Nodes per move: enough for sensible play, cheap enough for many games.
const DATAGEN_NODES: u64 = 5_000;

fn read_openings(path: &str) -> Result<Vec<Position>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let openings: Vec<Position> = text
        .lines()
        .enumerate()
        .map(|(i, fen)| Position::from_fen(fen).map_err(|e| format!("line {}: {e}", i + 1)))
        .collect::<Result<_, _>>()?;
    if openings.is_empty() {
        return Err("no positions".into());
    }
    Ok(openings)
}

fn generate(path: &str, numbers: &[&str], openings: &[Position]) -> ExitCode {
    let numbers: Result<Vec<u64>, _> = numbers.iter().map(|n| n.parse()).collect();
    let (positions, threads, seed) = match numbers.as_deref() {
        Ok([positions]) => (*positions, 1, 1),
        Ok([positions, threads]) => (*positions, *threads, 1),
        Ok([positions, threads, seed]) => (*positions, *threads, *seed),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let config = datagen::Config {
        positions,
        nodes: DATAGEN_NODES,
        threads: threads.clamp(1, 1024) as usize,
        seed,
    };
    match datagen::generate(path.as_ref(), &config, openings) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{path}: {e}");
            ExitCode::FAILURE
        }
    }
}
