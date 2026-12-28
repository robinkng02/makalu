//! Generates training data for the evaluation network by self-play.
//!
//! All data comes from this engine's own search and evaluation.

pub mod record;
mod rescore;
mod rng;
mod selfplay;

use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chess_core::Position;
use search::TranspositionTable;

pub use rescore::rescore;
use rng::Rng;
use selfplay::play_game;

const HASH_MB_PER_THREAD: usize = 8;
const REPORT_INTERVAL: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Stop after at least this many positions.
    pub positions: u64,
    /// Search nodes per move.
    pub nodes: u64,
    pub threads: usize,
    /// Different seeds give different games.
    pub seed: u64,
}

struct Output<W> {
    writer: W,
    positions: u64,
    games: u64,
    last_report: Instant,
}

/// Plays games on all threads and writes their positions to the new file
/// `path`. They start near one of `openings`, which must not all be decided, or
/// near the start position if there are none. Games are written whole, so an interrupted run stays usable.
pub fn generate(path: &Path, config: &Config, openings: &[Position]) -> io::Result<()> {
    // Hours of data must not be overwritten by accident.
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let start = Instant::now();
    let output = Mutex::new(Output {
        writer: BufWriter::with_capacity(1 << 20, file),
        positions: 0,
        games: 0,
        last_report: start,
    });
    // Spreads neighbouring seeds over unrelated game numbers.
    let first_game = Rng::new(config.seed).next_u64();
    let next_game = AtomicU64::new(0);

    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..config.threads)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(search::STACK_SIZE)
                    .spawn_scoped(scope, || {
                        worker(config, openings, first_game, &next_game, &output, start)
                    })
                    .expect("the system can start a thread")
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|w| w.join().expect("worker panicked"))
    })?;

    let mut output = output.into_inner().expect("no worker panicked");
    output.writer.flush()?;
    report(&output, start);
    Ok(())
}

fn worker<W: Write>(
    config: &Config,
    openings: &[Position],
    first_game: u64,
    next_game: &AtomicU64,
    output: &Mutex<Output<W>>,
    start: Instant,
) -> io::Result<()> {
    let tt = TranspositionTable::new(HASH_MB_PER_THREAD);
    loop {
        let game = first_game.wrapping_add(next_game.fetch_add(1, Ordering::Relaxed));
        let records = play_game(game, config.nodes, openings, &tt);

        let mut output = output.lock().expect("no worker panicked");
        if output.positions >= config.positions {
            return Ok(());
        }
        output.writer.write_all(records.as_flattened())?;
        output.positions += records.len() as u64;
        output.games += 1;
        if output.last_report.elapsed() >= REPORT_INTERVAL {
            output.last_report = Instant::now();
            report(&output, start);
        }
    }
}

fn report<W>(output: &Output<W>, start: Instant) {
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "{} positions, {} games, {:.0} positions/s",
        output.positions,
        output.games,
        output.positions as f64 / secs.max(1e-9)
    );
}
