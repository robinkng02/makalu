//! Engine binary.
//!
//! - no arguments: UCI on stdin/stdout
//! - `bench [depth]`: fixed-depth search benchmark (node-count fingerprint + nps)
//! - `perftbench`: move generation benchmark, non-zero exit on wrong counts
//! - `datagen <file> <positions> [threads] [seed]`: self-play training data
//! - `rescore <in> <out> <nodes> <threads>`: training data with new scores

mod bench;
mod uci;

use std::process::ExitCode;

const USAGE: &str = "usage: makalu [bench [depth] | perftbench \
    | datagen <file> <positions> [threads] [seed] | rescore <in> <out> <nodes> <threads>]";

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
        ["datagen", path, numbers @ ..] => generate(path, numbers),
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

fn generate(path: &str, numbers: &[&str]) -> ExitCode {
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
    match datagen::generate(path.as_ref(), &config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{path}: {e}");
            ExitCode::FAILURE
        }
    }
}
