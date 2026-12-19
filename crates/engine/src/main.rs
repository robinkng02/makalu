//! Engine binary.
//!
//! Without arguments it speaks UCI on stdin/stdout. `engine bench` runs the
//! perft benchmark and exits non-zero on a wrong node count.

mod bench;
mod uci;

use std::process::ExitCode;

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        None => match uci::Uci::new(std::io::stdout()).run(std::io::stdin().lock()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("I/O error: {e}");
                ExitCode::FAILURE
            }
        },
        Some("bench") => {
            if bench::run() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Some(other) => {
            eprintln!("unknown argument '{other}'; usage: engine [bench]");
            ExitCode::from(2)
        }
    }
}
