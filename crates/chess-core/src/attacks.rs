//! Attacks of the pieces and relations between squares. All tables are built
//! by `const` evaluation. Those for the sliders are kept small on purpose, so
//! that they do not push the network out of the cache.

use crate::bitboard::Bitboard;
use crate::types::{Color, Square};

const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_DELTAS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const WHITE_PAWN_DELTAS: [(i8, i8); 2] = [(-1, 1), (1, 1)];
const BLACK_PAWN_DELTAS: [(i8, i8); 2] = [(-1, -1), (1, -1)];

const fn leaper_table(deltas: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0;
    while sq < 64 {
        let (file, rank) = ((sq % 8) as i8, (sq / 8) as i8);
        let mut bits = 0u64;
        let mut i = 0;
        while i < deltas.len() {
            let (f, r) = (file + deltas[i].0, rank + deltas[i].1);
            if f >= 0 && f < 8 && r >= 0 && r < 8 {
                bits |= 1u64 << (r * 8 + f);
            }
            i += 1;
        }
        table[sq] = Bitboard(bits);
        sq += 1;
    }
    table
}

static KNIGHT: [Bitboard; 64] = leaper_table(&KNIGHT_DELTAS);
static KING: [Bitboard; 64] = leaper_table(&KING_DELTAS);
static PAWN: [[Bitboard; 64]; 2] = [
    leaper_table(&WHITE_PAWN_DELTAS),
    leaper_table(&BLACK_PAWN_DELTAS),
];

/// Squares from `sq` in one direction up to the first blocker, which is included.
const fn walk(sq: usize, occupied: u64, (df, dr): (i8, i8)) -> u64 {
    let (mut file, mut rank) = ((sq % 8) as i8 + df, (sq / 8) as i8 + dr);
    let mut squares = 0;
    while file >= 0 && file < 8 && rank >= 0 && rank < 8 {
        let square = 1 << (rank * 8 + file);
        squares |= square;
        if occupied & square != 0 {
            break;
        }
        file += df;
        rank += dr;
    }
    squares
}

/// The whole line through `sq` in a direction and its opposite, without `sq`.
const fn line_through(sq: usize, (df, dr): (i8, i8)) -> u64 {
    walk(sq, 0, (df, dr)) | walk(sq, 0, (-df, -dr))
}

/// The lines through a square, without the square itself.
struct Lines {
    file: u64,
    diagonal: u64,
    antidiagonal: u64,
}

static LINES_THROUGH: [Lines; 64] = {
    let mut lines = [const {
        Lines {
            file: 0,
            diagonal: 0,
            antidiagonal: 0,
        }
    }; 64];
    let mut sq = 0;
    while sq < 64 {
        lines[sq] = Lines {
            file: line_through(sq, (0, 1)),
            diagonal: line_through(sq, (1, 1)),
            antidiagonal: line_through(sq, (1, -1)),
        };
        sq += 1;
    }
    lines
};

/// Attacks along a rank by the file of the slider and the blockers on the files
/// b to g. A blocker on the edge changes nothing.
static RANK_ATTACKS: [[u8; 64]; 8] = {
    let mut attacks = [[0; 64]; 8];
    let mut file = 0;
    while file < 8 {
        let mut inner = 0;
        while inner < 64 {
            let occupied = (inner as u64) << 1;
            attacks[file][inner] =
                (walk(file, occupied, (1, 0)) | walk(file, occupied, (-1, 0))) as u8;
            inner += 1;
        }
        file += 1;
    }
    attacks
};

/// By two squares: those strictly between them, and the full line through them.
/// Empty if the squares share no line.
struct Relations {
    between: [[Bitboard; 64]; 64],
    line: [[Bitboard; 64]; 64],
}

static RELATIONS: Relations = {
    let mut between = [[Bitboard::EMPTY; 64]; 64];
    let mut line = [[Bitboard::EMPTY; 64]; 64];
    let mut i = 0;
    while i < 64 * KING_DELTAS.len() {
        let (a, direction) = (i / KING_DELTAS.len(), KING_DELTAS[i % KING_DELTAS.len()]);
        let through = line_through(a, direction) | 1 << a;
        let mut rest = walk(a, 0, direction);
        while rest != 0 {
            let b = rest.trailing_zeros() as usize;
            between[a][b] = Bitboard(walk(a, 1 << b, direction) & !(1 << b));
            line[a][b] = Bitboard(through);
            rest &= rest - 1;
        }
        i += 1;
    }
    Relations { between, line }
};

#[inline(always)]
pub fn knight(sq: Square) -> Bitboard {
    KNIGHT[sq.index()]
}

#[inline(always)]
pub fn king(sq: Square) -> Bitboard {
    KING[sq.index()]
}

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline(always)]
pub fn pawn(color: Color, sq: Square) -> Bitboard {
    PAWN[color.index()][sq.index()]
}

/// Attacks of a slider on `sq` along `line`. Subtracting the slider from the
/// blockers flips every bit from it up to the first blocker. The other
/// direction does the same on the board turned upside down.
#[inline(always)]
fn along(line: u64, sq: Square, occupied: Bitboard) -> u64 {
    let slider = 1u64 << sq.index();
    let blockers = occupied.0 & line;
    let up = blockers.wrapping_sub(slider);
    let down = blockers.swap_bytes().wrapping_sub(slider.swap_bytes());
    (up ^ down.swap_bytes()) & line
}

#[inline(always)]
pub fn bishop(sq: Square, occupied: Bitboard) -> Bitboard {
    let lines = &LINES_THROUGH[sq.index()];
    Bitboard(along(lines.diagonal, sq, occupied) | along(lines.antidiagonal, sq, occupied))
}

#[inline(always)]
pub fn rook(sq: Square, occupied: Bitboard) -> Bitboard {
    // Turning the board upside down keeps a rank as it is, so ranks need a table.
    let (file, rank_start) = (sq.index() % 8, sq.index() / 8 * 8);
    let inner = (occupied.0 >> (rank_start + 1)) as usize % 64;
    let rank = u64::from(RANK_ATTACKS[file][inner]) << rank_start;
    Bitboard(along(LINES_THROUGH[sq.index()].file, sq, occupied) | rank)
}

#[inline(always)]
pub fn queen(sq: Square, occupied: Bitboard) -> Bitboard {
    bishop(sq, occupied) | rook(sq, occupied)
}

/// Squares strictly between `a` and `b` if they share a line, otherwise empty.
#[inline(always)]
pub fn between(a: Square, b: Square) -> Bitboard {
    RELATIONS.between[a.index()][b.index()]
}

/// The full board line through `a` and `b` if they share one, otherwise empty.
#[inline(always)]
pub fn line(a: Square, b: Square) -> Bitboard {
    RELATIONS.line[a.index()][b.index()]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slow reference implementation for cross-checking the lookups.
    fn slow_slider(sq: Square, occ: u64, dirs: &[(i8, i8)]) -> u64 {
        let mut attacks = 0;
        for &(df, dr) in dirs {
            let (mut f, mut r) = (sq.file() as i8 + df, sq.rank() as i8 + dr);
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let b = 1u64 << (r * 8 + f);
                attacks |= b;
                if occ & b != 0 {
                    break;
                }
                f += df;
                r += dr;
            }
        }
        attacks
    }

    #[test]
    fn sliders_match_reference() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..2_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let occ = state & (state >> 3);
            for i in 0..64 {
                let sq = Square::from_index(i).unwrap();
                let rook_ref = slow_slider(sq, occ, &[(1, 0), (-1, 0), (0, 1), (0, -1)]);
                let bishop_ref = slow_slider(sq, occ, &[(1, 1), (1, -1), (-1, 1), (-1, -1)]);
                assert_eq!(rook(sq, Bitboard(occ)).0, rook_ref);
                assert_eq!(bishop(sq, Bitboard(occ)).0, bishop_ref);
            }
        }
    }

    #[test]
    fn relations() {
        assert_eq!(
            between(Square::A1, Square::A4),
            Square::A2.bb() | Square::A3.bb()
        );
        assert_eq!(
            between(Square::C1, Square::F4),
            Square::D2.bb() | Square::E3.bb()
        );
        assert!(between(Square::A1, Square::B3).is_empty());
        assert!(between(Square::E4, Square::E5).is_empty());
        assert_eq!(line(Square::A1, Square::H8).count(), 8);
        assert!(line(Square::A1, Square::B3).is_empty());
        assert_eq!(knight(Square::A1), Square::B3.bb() | Square::C2.bb());
        assert_eq!(pawn(Color::White, Square::A2), Square::B3.bb());
        assert_eq!(pawn(Color::Black, Square::H7), Square::G6.bb());
    }
}
