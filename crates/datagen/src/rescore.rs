//! Replaces the scores of existing training positions by those of a new
//! search. The game results stay as they are.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use search::{Memory, STACK_SIZE, SearchLimits, TranspositionTable, search};

use crate::HASH_MB_PER_THREAD;
use crate::record::{RECORD_SIZE, decode};
use crate::selfplay::is_quiet;

/// Records read, searched and written at a time.
const BATCH: usize = 1 << 17;
/// Records a thread takes at a time. Neighbours are from the same game and
/// share much of the search.
const CHUNK: usize = 512;
/// Beyond this a position is won, and the exact score teaches nothing.
const MAX_SCORE: i32 = 3_000;
/// Byte that is 1 if the new best move is tactical, as such positions are
/// left out when data is generated.
const TACTICAL: usize = 27;

/// Writes the records of `input` with new scores to `output`, in the same
/// order. An existing `output` is continued.
pub fn rescore(input: &Path, output: &Path, nodes: u64, threads: usize) -> io::Result<()> {
    let mut reader = File::open(input)?;
    // Not opened for appending: Windows refuses to shorten such a file.
    let mut writer = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(output)?;
    // An interrupted run may have ended within a record.
    let mut done = writer.metadata()?.len() / RECORD_SIZE as u64;
    writer.set_len(done * RECORD_SIZE as u64)?;
    writer.seek(SeekFrom::End(0))?;
    let total = reader.metadata()?.len() / RECORD_SIZE as u64;
    reader.seek(SeekFrom::Start(done * RECORD_SIZE as u64))?;

    let mut workers: Vec<_> = (0..threads)
        .map(|_| (TranspositionTable::new(HASH_MB_PER_THREAD), Memory::new()))
        .collect();
    let (start, first) = (Instant::now(), done);
    while done < total {
        let count = (total - done).min(BATCH as u64) as usize;
        let mut records = vec![[0; RECORD_SIZE]; count];
        reader.read_exact(records.as_flattened_mut())?;
        let chunks = Mutex::new(records.chunks_mut(CHUNK));
        std::thread::scope(|scope| {
            for (tt, memory) in &mut workers {
                let chunks = &chunks;
                let work = move || {
                    let next = || chunks.lock().expect("no worker panicked").next();
                    while let Some(chunk) = next() {
                        for record in chunk {
                            update(record, nodes, tt, memory);
                        }
                    }
                };
                std::thread::Builder::new()
                    .stack_size(STACK_SIZE)
                    .spawn_scoped(scope, work)
                    .expect("the system can start a thread");
            }
        });
        writer.write_all(records.as_flattened())?;
        done += count as u64;
        let rate = (done - first) as f64 / start.elapsed().as_secs_f64();
        eprintln!("{done} of {total} positions, {rate:.0} positions/s");
    }
    Ok(())
}

/// Leaves a record that is no legal position as it is.
fn update(
    record: &mut [u8; RECORD_SIZE],
    nodes: u64,
    tt: &TranspositionTable,
    memory: &mut Memory,
) {
    let Some(pos) = decode(record) else { return };
    let limits = SearchLimits {
        nodes: Some(nodes),
        ..Default::default()
    };
    let stop = AtomicBool::new(false);
    let result = search(&pos, &[], &limits, &stop, tt, memory, &mut [], |_| {});
    let score = result.score.clamp(-MAX_SCORE, MAX_SCORE) as i16;
    record[24..26].copy_from_slice(&score.to_le_bytes());
    record[TACTICAL] = u8::from(!is_quiet(&pos, result.best_move));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selfplay::play_game;

    #[test]
    fn interrupted_runs_are_continued_and_only_labels_change() {
        let old = play_game(1, 200, &[], &TranspositionTable::new(1));
        let dir = std::env::temp_dir().join(format!("makalu-rescore-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (input, output) = (dir.join("in"), dir.join("out"));
        std::fs::write(&input, old.as_flattened()).unwrap();
        // The first record is done, the second was cut off.
        std::fs::write(&output, &old.as_flattened()[..RECORD_SIZE + 5]).unwrap();

        rescore(&input, &output, 100, 2).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let (new, rest) = bytes.as_chunks::<RECORD_SIZE>();
        assert!(rest.is_empty());
        assert_eq!(new.len(), old.len());
        assert_eq!(new[0], old[0]);
        for (new, old) in new.iter().zip(&old) {
            assert_eq!(new[..24], old[..24]);
            assert_eq!(new[26], old[26]);
            assert_eq!(new[28..], old[28..]);
        }
        assert!(
            new.iter()
                .zip(&old)
                .any(|(new, old)| new[24..26] != old[24..26])
        );
    }
}
