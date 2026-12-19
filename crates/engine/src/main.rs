//! Engine binary.
//!
//! - no arguments: UCI on stdin/stdout
//! - `bench [depth]`: fixed-depth search benchmark (node-count fingerprint + nps)
//! - `perftbench`: move generation benchmark, non-zero exit on wrong counts

mod bench;
mod uci;

use std::process::ExitCode;

const USAGE: &str = "usage: engine [bench [depth] | perftbench]";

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
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
