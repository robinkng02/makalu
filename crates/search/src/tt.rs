//! Transposition table: a hash map from positions to search results.
//!
//! Each entry is one `u64`, stored atomically (relaxed), so the table can be
//! shared by several search threads without locks. A torn or colliding entry
//! can only produce a wrong score or a wrong move suggestion; moves from the
//! table are only played if they appear in the legal move list.
//!
//! Entry layout (bits):
//!   0-15  key check (low 16 bits of the Zobrist hash)
//!  16-31  best move
//!  32-47  score (i16, mate scores relative to the stored node)
//!  48-55  depth
//!  56-57  bound (0 = empty slot)
//!  58-63  age (search generation)

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use chess_core::Move;

use crate::score::{MATE_BOUND, Score};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// Score is at most the stored value (fail-low).
    Upper = 1,
    /// Score is at least the stored value (fail-high).
    Lower = 2,
    Exact = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtEntry {
    /// `Move::NULL` if no best move is known.
    pub mv: Move,
    pub score: Score,
    pub depth: i32,
    pub bound: Bound,
}

pub const DEFAULT_HASH_MB: usize = 16;
pub const MAX_HASH_MB: usize = 32_768;

const AGE_MASK: u8 = 0x3F;
/// A shallower result still replaces an entry this many plies deeper.
const DEPTH_MARGIN: i32 = 3;

pub struct TranspositionTable {
    entries: Box<[AtomicU64]>,
    age: AtomicU8,
}

impl TranspositionTable {
    pub fn new(megabytes: usize) -> TranspositionTable {
        let count = (megabytes.clamp(1, MAX_HASH_MB) << 20) / size_of::<AtomicU64>();
        let table = TranspositionTable {
            entries: allocate(count),
            age: AtomicU8::new(0),
        };
        // Touches the memory now instead of during the first search.
        table.clear();
        table
    }

    pub fn clear(&self) {
        for entry in &self.entries {
            entry.store(0, Relaxed);
        }
        self.age.store(0, Relaxed);
    }

    /// Marks entries of previous searches as replaceable.
    pub fn new_search(&self) {
        let next = (self.age.load(Relaxed) + 1) & AGE_MASK;
        self.age.store(next, Relaxed);
    }

    #[inline(always)]
    fn slot(&self, hash: u64) -> &AtomicU64 {
        // Multiply-shift maps the hash uniformly onto any table size.
        let index = ((u128::from(hash) * self.entries.len() as u128) >> 64) as usize;
        &self.entries[index]
    }

    /// Starts loading the entry of `hash`, which is rarely in a cache, while
    /// other work goes on.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub fn prefetch(&self, hash: u64) {
        let slot = std::ptr::from_ref(self.slot(hash));
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a hint that has no effect on memory, on a valid address.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(slot.cast());
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as above.
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{}]", in(reg) slot, options(nostack, readonly, preserves_flags));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = slot;
    }

    /// Looks up `hash`; `ply` converts stored mate scores back to root distance.
    #[inline]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<TtEntry> {
        let data = self.slot(hash).load(Relaxed);
        let bound = match (data >> 56) & 3 {
            1 => Bound::Upper,
            2 => Bound::Lower,
            3 => Bound::Exact,
            _ => return None,
        };
        if data as u16 != hash as u16 {
            return None;
        }
        Some(TtEntry {
            mv: Move::from_raw((data >> 16) as u16),
            score: score_from_tt((data >> 32) as u16 as i16 as Score, ply),
            depth: i32::from((data >> 48) as u8),
            bound,
        })
    }

    #[inline]
    pub fn store(&self, hash: u64, mv: Move, score: Score, depth: i32, bound: Bound, ply: usize) {
        let slot = self.slot(hash);
        let old = slot.load(Relaxed);
        let age = self.age.load(Relaxed);
        let same_position = old as u16 == hash as u16 && (old >> 56) & 3 != 0;

        let old_depth = i32::from((old >> 48) as u8);
        let old_age = (old >> 58) as u8;
        let replace = !same_position
            || bound == Bound::Exact
            || depth + DEPTH_MARGIN >= old_depth
            || old_age != age;
        if !replace {
            return;
        }
        // Keep a known best move if this result has none.
        let mv = if mv.is_null() && same_position {
            (old >> 16) as u16
        } else {
            mv.raw()
        };
        let score = score_to_tt(score, ply) as i16 as u16;
        let depth = depth.clamp(0, i32::from(u8::MAX)) as u8;

        let data = u64::from(hash as u16)
            | u64::from(mv) << 16
            | u64::from(score) << 32
            | u64::from(depth) << 48
            | (bound as u64) << 56
            | u64::from(age) << 58;
        slot.store(data, Relaxed);
    }

    /// Permille of sampled slots filled during the current search (UCI `hashfull`).
    pub fn hashfull(&self) -> u32 {
        let age = self.age.load(Relaxed);
        let sample = self.entries.len().min(1000);
        let used = self.entries[..sample]
            .iter()
            .map(|e| e.load(Relaxed))
            .filter(|&d| (d >> 56) & 3 != 0 && (d >> 58) as u8 == age)
            .count();
        (used * 1000 / sample.max(1)) as u32
    }
}

/// `count` empty entries, in huge pages where the system offers them on
/// request: nearly every access hits another page, and with small ones the
/// processor keeps looking up addresses.
#[allow(unsafe_code)]
fn allocate(count: usize) -> Box<[AtomicU64]> {
    let entries = Box::<[AtomicU64]>::new_zeroed_slice(count);
    #[cfg(target_os = "linux")]
    {
        use std::ffi::{c_int, c_void};
        unsafe extern "C" {
            fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
        }
        const PAGE: usize = 4096;
        const MADV_HUGEPAGE: c_int = 14;
        let start = entries.as_ptr().cast::<u8>();
        let skipped = start.align_offset(PAGE);
        let length = size_of_val(&*entries).saturating_sub(skipped) / PAGE * PAGE;
        // SAFETY: only whole pages inside the allocation, whose content the
        // advice does not change. If the system refuses, small pages remain.
        unsafe { madvise(start.add(skipped).cast_mut().cast(), length, MADV_HUGEPAGE) };
    }
    // SAFETY: all zeros is a valid `AtomicU64`.
    unsafe { entries.assume_init() }
}

/// Mate scores are stored relative to the node, so a transposition at a
/// different ply still reports the correct distance to mate.
#[inline(always)]
fn score_to_tt(score: Score, ply: usize) -> Score {
    if score >= MATE_BOUND {
        score + ply as Score
    } else if score <= -MATE_BOUND {
        score - ply as Score
    } else {
        score
    }
}

#[inline(always)]
fn score_from_tt(score: Score, ply: usize) -> Score {
    if score >= MATE_BOUND {
        score - ply as Score
    } else if score <= -MATE_BOUND {
        score + ply as Score
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::MATE;
    use chess_core::Square;
    use chess_core::moves::flag;

    #[test]
    fn store_and_probe_roundtrip() {
        let tt = TranspositionTable::new(1);
        let mv = Move::new(Square::E2, Square::E4, flag::DOUBLE_PUSH);
        tt.store(0xDEAD_BEEF_1234_5678, mv, -123, 7, Bound::Lower, 3);
        let e = tt.probe(0xDEAD_BEEF_1234_5678, 3).unwrap();
        assert_eq!(
            e,
            TtEntry {
                mv,
                score: -123,
                depth: 7,
                bound: Bound::Lower
            }
        );
        // Same slot, different key check: no hit.
        assert!(tt.probe(0xDEAD_BEEF_1234_5679, 3).is_none());
    }

    #[test]
    fn mate_scores_are_relative_to_the_node() {
        let tt = TranspositionTable::new(1);
        let hash = 42;
        // Mate in 3 plies from a node at ply 5 = MATE - 8 from the root.
        tt.store(hash, Move::NULL, MATE - 8, 4, Bound::Exact, 5);
        // Reached again at ply 2: mate is now 3 + 2 plies from the root.
        assert_eq!(tt.probe(hash, 2).unwrap().score, MATE - 5);
    }

    #[test]
    fn deeper_entries_survive_shallow_bounds_of_the_same_search() {
        let tt = TranspositionTable::new(1);
        let hash = 7;
        tt.store(hash, Move::NULL, 10, 12, Bound::Lower, 0);
        tt.store(hash, Move::NULL, 20, 2, Bound::Upper, 0);
        assert_eq!(tt.probe(hash, 0).unwrap().depth, 12);
        tt.new_search();
        tt.store(hash, Move::NULL, 20, 2, Bound::Upper, 0);
        assert_eq!(tt.probe(hash, 0).unwrap().depth, 2);
    }

    #[test]
    fn clear_empties_the_table() {
        let tt = TranspositionTable::new(1);
        tt.store(99, Move::NULL, 0, 1, Bound::Exact, 0);
        assert!(tt.hashfull() <= 1000);
        tt.clear();
        assert!(tt.probe(99, 0).is_none());
    }
}
