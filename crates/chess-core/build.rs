//! Generates slider attack tables (fancy magic bitboards) and square-relation
//! tables at build time. The output is deterministic, so the engine needs no
//! runtime initialisation and has no global mutable state.
//!
//! Square numbering: a1 = 0, h1 = 7, a8 = 56, h8 = 63.

use std::{env, fmt::Write as _, fs, path::PathBuf};

type Dirs = [(i8, i8); 4];

const ROOK_DIRS: Dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: Dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn on_board(file: i8, rank: i8) -> bool {
    (0..8).contains(&file) && (0..8).contains(&rank)
}

fn bit(file: i8, rank: i8) -> u64 {
    1u64 << (rank * 8 + file)
}

fn coords(sq: usize) -> (i8, i8) {
    ((sq % 8) as i8, (sq / 8) as i8)
}

/// Attacks of a slider on `sq` given the blocker set `occ` (slow reference).
fn sliding_attacks(sq: usize, occ: u64, dirs: &Dirs) -> u64 {
    let (f0, r0) = coords(sq);
    let mut attacks = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while on_board(f, r) {
            attacks |= bit(f, r);
            if occ & bit(f, r) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    attacks
}

/// Squares whose occupancy can influence the attack set: every ray square
/// except the last one, because a blocker on the edge changes nothing.
fn relevant_mask(sq: usize, dirs: &Dirs) -> u64 {
    let (f0, r0) = coords(sq);
    let mut mask = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while on_board(f + df, r + dr) {
            mask |= bit(f, r);
            f += df;
            r += dr;
        }
    }
    mask
}

/// xorshift64* — deterministic, fast, good enough for magic search.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Candidates with few set bits find magics much faster.
    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    table: Vec<u64>,
}

fn find_magic(sq: usize, dirs: &Dirs, rng: &mut Rng) -> Magic {
    let mask = relevant_mask(sq, dirs);
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let size = 1usize << bits;

    // Enumerate all blocker subsets of the mask (Carry-Rippler).
    let mut occupancies = Vec::with_capacity(size);
    let mut reference = Vec::with_capacity(size);
    let mut subset = 0u64;
    loop {
        occupancies.push(subset);
        reference.push(sliding_attacks(sq, subset, dirs));
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }

    let mut table = vec![0u64; size];
    let mut epoch = vec![0u32; size];
    let mut attempt = 0u32;
    loop {
        let magic = rng.sparse();
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        attempt += 1;
        let ok = occupancies.iter().zip(&reference).all(|(&occ, &att)| {
            let idx = (occ.wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != attempt {
                epoch[idx] = attempt;
                table[idx] = att;
                true
            } else {
                // Constructive collisions (same attack set) are allowed.
                table[idx] == att
            }
        });
        if ok {
            return Magic {
                mask,
                magic,
                shift,
                table,
            };
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut out = String::with_capacity(4 << 20);
    let mut slider_table: Vec<u64> = Vec::new();

    for (name, dirs) in [("ROOK", &ROOK_DIRS), ("BISHOP", &BISHOP_DIRS)] {
        writeln!(out, "pub(crate) static {name}_MAGICS: [MagicEntry; 64] = [").unwrap();
        for sq in 0..64 {
            let m = find_magic(sq, dirs, &mut rng);
            writeln!(
                out,
                "    MagicEntry {{ mask: {:#018x}, magic: {:#018x}, shift: {}, offset: {} }},",
                m.mask,
                m.magic,
                m.shift,
                slider_table.len()
            )
            .unwrap();
            slider_table.extend_from_slice(&m.table);
        }
        out.push_str("];\n\n");
    }

    writeln!(
        out,
        "pub(crate) static SLIDER_ATTACKS: [u64; {}] = [",
        slider_table.len()
    )
    .unwrap();
    for chunk in slider_table.chunks(8) {
        out.push_str("   ");
        for v in chunk {
            write!(out, " {v:#x},").unwrap();
        }
        out.push('\n');
    }
    out.push_str("];\n\n");

    // BETWEEN[a][b]: squares strictly between a and b if aligned, else empty.
    // LINE[a][b]: the full line through a and b if aligned, else empty.
    let mut between = vec![[0u64; 64]; 64];
    let mut line = vec![[0u64; 64]; 64];
    for a in 0..64 {
        for b in 0..64 {
            if a == b {
                continue;
            }
            for dirs in [&ROOK_DIRS, &BISHOP_DIRS] {
                let from_a = sliding_attacks(a, 0, dirs);
                if from_a & (1u64 << b) != 0 {
                    line[a][b] = (from_a & sliding_attacks(b, 0, dirs)) | (1u64 << a) | (1u64 << b);
                    between[a][b] =
                        sliding_attacks(a, 1u64 << b, dirs) & sliding_attacks(b, 1u64 << a, dirs);
                }
            }
        }
    }
    for (name, data) in [("BETWEEN", &between), ("LINE", &line)] {
        writeln!(out, "pub(crate) static {name}: [[u64; 64]; 64] = [").unwrap();
        for row in data.iter() {
            out.push_str("    [");
            for v in row {
                write!(out, "{v:#x},").unwrap();
            }
            out.push_str("],\n");
        }
        out.push_str("];\n\n");
    }

    let path = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by cargo"))
        .join("attack_tables.rs");
    fs::write(path, out).expect("failed to write generated attack tables");
}
