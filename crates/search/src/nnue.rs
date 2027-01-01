//! Neural network evaluation: (768 -> 1024) x 2 -> 8 with SCReLU activation.
//!
//! The 768 inputs are piece type x own/opponent x square. The first layer
//! ("accumulator") sees the board once from each colour's side. Since a move
//! only changes a few inputs, accumulators are updated from a similar
//! position instead of being computed from scratch. A side whose king is on
//! files e-h sees the board mirrored, so only a king crossing the middle
//! needs another start for its half. The number of pieces on
//! the board selects one of the 8 outputs.
//!
//! The network is trained by `training/train.py`, which also defines the
//! file format and contains an integer reference of the inference.

use std::sync::LazyLock;

use chess_core::moves::List;
use chess_core::{Bitboard, Color, Piece, PieceType, Position, Square};

use crate::huge_pages;
use crate::score::{DRAW, MATE_BOUND, MAX_PLY, Score};

const INPUTS: usize = 768;
const HIDDEN: usize = 1024;
const BUCKETS: usize = 8;

/// Quantisation factors of the first layer and of the output weights.
const QA: i32 = 64;
const QB: i32 = 256;

static FILE: &[u8] = include_bytes!("../makalu.nnue");
static NETWORK: LazyLock<Box<Network>> = LazyLock::new(|| Network::parse(FILE));

/// Aligned to a huge page, so that all of it lies in such pages.
#[repr(align(0x20_0000))]
struct Network {
    feature_weights: [Row; INPUTS],
    feature_biases: [i16; HIDDEN],
    /// Per bucket, first the side to move's half, then the opponent's.
    output_weights: [[[i16; HIDDEN]; 2]; BUCKETS],
    output_biases: [i32; BUCKETS],
    scale: i32,
}

impl Network {
    /// The file is part of the binary, so a malformed one is a build error
    /// in spirit; tests catch it.
    fn parse(file: &[u8]) -> Box<Network> {
        let (header, body) = file.split_at(16);
        assert_eq!(&header[..8], b"KNNUE008", "unknown network format");
        let u32_at = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        assert_eq!(u32_at(8) as usize, HIDDEN, "unexpected layer size");

        let bytes = INPUTS * HIDDEN;
        let shorts = HIDDEN + BUCKETS * 2 * HIDDEN;
        assert_eq!(
            body.len(),
            bytes + 2 * shorts + 4 * BUCKETS,
            "unexpected network size"
        );
        let (rows, body) = body.split_at(bytes);
        let (weights, biases) = body.split_at(2 * shorts);
        let mut weights = weights
            .as_chunks()
            .0
            .iter()
            .map(|&bytes| i16::from_le_bytes(bytes));

        let mut net = Network::empty();
        net.scale = u32_at(12) as i32;
        let Network {
            feature_weights,
            feature_biases,
            output_weights,
            output_biases,
            ..
        } = &mut *net;
        for (target, &byte) in feature_weights.as_flattened_mut().iter_mut().zip(rows) {
            *target = byte as i8;
        }
        let targets = feature_biases
            .iter_mut()
            .chain(output_weights.as_flattened_mut().as_flattened_mut());
        for (target, weight) in targets.zip(&mut weights) {
            *target = weight;
        }
        for (target, &bytes) in output_biases.iter_mut().zip(biases.as_chunks().0) {
            *target = i32::from_le_bytes(bytes);
        }
        net
    }

    #[allow(unsafe_code)]
    fn empty() -> Box<Network> {
        let net = Box::<Network>::new_zeroed();
        huge_pages::advise(&*net);
        // SAFETY: all fields are integers, for which zeros are valid.
        unsafe { net.assume_init() }
    }

    /// Evaluation of a position with `count` pieces.
    fn output(&self, own: &Half, other: &Half, count: u32) -> Score {
        let bucket = (count as usize - 1) / 4;
        let weights = &self.output_weights[bucket];
        let sum = screlu_dot(own, &weights[0]).wrapping_add(screlu_dot(other, &weights[1]));
        let logit = i64::from(sum / QA + self.output_biases[bucket]);
        (logit * i64::from(self.scale) / i64::from(QA * QB)) as Score
    }
}

type Half = [i16; HIDDEN];

/// Weights of one input. Bytes, because updates wait for memory more than for
/// arithmetic.
type Row = [i8; HIDDEN];

/// Sum of `clamp(x, 0, QA)^2 * w`.
///
/// Written so the compiler vectorises it: `|w| <= 511`, so the first product
/// fits 16 bits. Partial sums may wrap, the total fits.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
fn plain_screlu_dot(values: &Half, weights: &Half) -> i32 {
    values.iter().zip(weights).fold(0i32, |sum, (&x, &w)| {
        let x = x.clamp(0, QA as i16);
        sum.wrapping_add(i32::from(x.wrapping_mul(w)) * i32::from(x))
    })
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use plain_screlu_dot as screlu_dot;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use x86::screlu_dot;

/// Compilers use only half the width of the registers for the plain version.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod x86 {
    #[cfg(not(target_feature = "avx512bw"))]
    use std::arch::x86_64::{
        __m256i as Register, _mm256_add_epi32 as add, _mm256_loadu_si256 as load,
        _mm256_madd_epi16 as multiply_and_add_pairs, _mm256_max_epi16 as max,
        _mm256_min_epi16 as min, _mm256_mullo_epi16 as multiply, _mm256_set1_epi16 as all,
    };
    #[cfg(target_feature = "avx512bw")]
    use std::arch::x86_64::{
        __m512i as Register, _mm512_add_epi32 as add, _mm512_loadu_si512 as load,
        _mm512_madd_epi16 as multiply_and_add_pairs, _mm512_max_epi16 as max,
        _mm512_min_epi16 as min, _mm512_mullo_epi16 as multiply, _mm512_set1_epi16 as all,
    };

    use super::{HIDDEN, Half, QA};

    /// Values per register.
    const LANES: usize = size_of::<Register>() / 2;
    /// Independent sums, so that no addition waits for the one before.
    const SUMS: usize = 4;

    /// Same as `plain_screlu_dot`.
    #[allow(unsafe_code)]
    pub(super) fn screlu_dot(values: &Half, weights: &Half) -> i32 {
        const { assert!(HIDDEN.is_multiple_of(SUMS * LANES)) };
        let values = values.as_chunks::<LANES>().0.as_chunks::<SUMS>().0;
        let weights = weights.as_chunks::<LANES>().0.as_chunks::<SUMS>().0;
        // SAFETY: the instructions are enabled for the whole program, see the
        // cfg above. Each load is unaligned and covers exactly the array of
        // `LANES` values the reference points to. A register is plain data of
        // the same size as the array of sums.
        let sums: [i32; LANES / 2] = unsafe {
            let (zero, one) = (all(0), all(QA as i16));
            let mut sums = [zero; SUMS];
            for (values, weights) in values.iter().zip(weights) {
                for (sum, (x, w)) in sums.iter_mut().zip(values.iter().zip(weights)) {
                    let x = min(max(load(x.as_ptr().cast()), zero), one);
                    let product = multiply(x, load(w.as_ptr().cast()));
                    *sum = add(*sum, multiply_and_add_pairs(product, x));
                }
            }
            let [a, b, c, d] = sums;
            std::mem::transmute::<Register, _>(add(add(a, b), add(c, d)))
        };
        sums.iter().fold(0, |total, &sum| total.wrapping_add(sum))
    }
}

/// How a side sees the board: from its own first rank, and mirrored if its
/// king is on files e-h.
#[derive(Clone, Copy, PartialEq, Eq)]
struct View {
    color: Color,
    /// Applied to square numbers.
    flip: u8,
}

impl View {
    fn of(color: Color, pos: &Position) -> View {
        let king = pos.king_square(color);
        let ranks = if color == Color::White { 0 } else { 56 };
        let files = if king.file() >= 4 { 7 } else { 0 };
        View {
            color,
            flip: ranks ^ files,
        }
    }

    /// Input index of a piece.
    fn feature(self, (piece, square): Change) -> usize {
        let own = piece.color() == self.color;
        let plane = piece.piece_type().index() + if own { 0 } else { 6 };
        64 * plane + usize::from(square as u8 ^ self.flip)
    }
}

/// First-layer output for both colours, with the pieces it was built from.
///
/// The halves start at a cache line, or else many registers read from them
/// would lie across two lines.
#[derive(Clone)]
#[repr(C, align(64))]
struct Accumulator {
    halves: [Half; 2],
    views: [View; 2],
    pieces: Pieces,
}

/// One half of an [`Accumulator`] on its own.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Crossing {
    half: Half,
    pieces: Pieces,
}

/// The pieces on the board, quick to compare: one bit board for each bit of
/// the number of the piece on a square. Zero stands for an empty square, the
/// last bit for black.
#[derive(Clone, Copy)]
struct Pieces([Bitboard; 4]);

impl Pieces {
    const NONE: Pieces = Pieces([Bitboard::EMPTY; 4]);

    fn of(pos: &Position) -> Pieces {
        let [pawns, knights, bishops, rooks, queens, kings] =
            PieceType::ALL.map(|piece| pos.pieces(piece));
        Pieces([
            pawns | bishops | queens,
            knights | bishops | kings,
            rooks | queens | kings,
            pos.color(Color::Black),
        ])
    }

    fn at(&self, square: Square) -> Option<Piece> {
        let bit = |i: usize| usize::from(self.0[i].contains(square));
        let piece = (bit(0) | bit(1) << 1 | bit(2) << 2).checked_sub(1)?;
        Some(Piece::new(Color::ALL[bit(3)], PieceType::ALL[piece]))
    }

    /// Squares on which the boards differ.
    fn difference(&self, other: &Pieces) -> Bitboard {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| self.0[i] ^ other.0[i]);
        a | b | c | d
    }
}

/// Most squares a single move changes, except for castling: en passant
/// empties two and fills one.
const ONE_MOVE: u32 = 3;

/// A piece that was removed from or added to a square.
type Change = (Piece, Square);

/// The difference between two positions, split into removed and added pieces.
struct Changes {
    removed: List<Change, 32>,
    added: List<Change, 32>,
}

impl Changes {
    fn between(old: &Pieces, new: &Pieces) -> Changes {
        let mut changes = Changes {
            removed: List::new(),
            added: List::new(),
        };
        for square in old.difference(new) {
            if let Some(piece) = old.at(square) {
                changes.removed.push((piece, square));
            }
            if let Some(piece) = new.at(square) {
                changes.added.push((piece, square));
            }
        }
        changes
    }
}

/// Writes `base` with the given changes applied to `target`, in as few passes
/// over the layer as possible: a plain move and a capture take one each.
fn apply(net: &Network, view: View, base: &Half, changes: &Changes, target: &mut Half) {
    let weights = |&change: &Change| &net.feature_weights[view.feature(change)];
    let (mut removed, mut added) = (changes.removed.as_slice(), changes.added.as_slice());
    // Only the first pass reads the base, later ones continue on the target.
    let mut base = Some(base);
    while let ([from, rest @ ..], [to, later @ ..]) = (removed, added) {
        removed = match rest {
            [captured, others @ ..] if rest.len() > later.len() => {
                let from = [weights(from), weights(captured)];
                replace(target, base.take(), from, weights(to));
                others
            }
            _ => {
                replace(target, base.take(), [weights(from)], weights(to));
                rest
            }
        };
        added = later;
    }
    if let Some(base) = base {
        *target = *base;
    }
    for change in removed {
        for (value, weight) in target.iter_mut().zip(weights(change)) {
            *value = value.wrapping_sub(i16::from(*weight));
        }
    }
    for change in added {
        for (value, weight) in target.iter_mut().zip(weights(change)) {
            *value = value.wrapping_add(i16::from(*weight));
        }
    }
}

/// One pass that takes the inputs `from` out and puts `to` in. Reads `base`,
/// or `target` itself if there is none.
fn replace<const N: usize>(target: &mut Half, base: Option<&Half>, from: [&Row; N], to: &Row) {
    let change = |i: usize| {
        let taken = from.iter().map(|weights| i16::from(weights[i]));
        taken.fold(i16::from(to[i]), i16::wrapping_sub)
    };
    match base {
        Some(base) => {
            for i in 0..HIDDEN {
                target[i] = base[i].wrapping_add(change(i));
            }
        }
        None => {
            for (i, value) in target.iter_mut().enumerate() {
                *value = value.wrapping_add(change(i));
            }
        }
    }
}

/// Evaluates positions of a search tree, reusing earlier accumulators.
///
/// One accumulator is kept per ply. Whatever position it belongs to, it is a
/// valid starting point, because updates are derived from the actual piece
/// difference. So nothing ever needs to be invalidated.
pub struct Evaluator {
    net: &'static Network,
    stack: Box<[Accumulator]>,
    /// By colour and half of the board its king is on: the accumulator after
    /// the last crossing to it. Closer to the next one than an empty board.
    crossings: Box<[[Crossing; 2]; 2]>,
}

impl Evaluator {
    pub fn new() -> Evaluator {
        let net: &Network = &NETWORK;
        let empty = Accumulator {
            halves: [net.feature_biases; 2],
            views: Color::ALL.map(|color| View { color, flip: 0 }),
            pieces: Pieces::NONE,
        };
        let crossing = Crossing {
            half: net.feature_biases,
            pieces: Pieces::NONE,
        };
        Evaluator {
            net,
            stack: vec![empty; MAX_PLY].into_boxed_slice(),
            crossings: Box::new([[crossing; 2]; 2]),
        }
    }

    /// Static evaluation in centipawns from the side to move's point of view.
    pub fn evaluate(&mut self, pos: &Position, ply: usize) -> Score {
        if pos.is_insufficient_material() {
            return DRAW;
        }
        let pieces = Pieces::of(pos);
        let views = Color::ALL.map(|color| View::of(color, pos));
        // The search often evaluates a node again, for example to search it
        // deeper. Then everything is in place.
        let known = &self.stack[ply];
        if known.views != views || known.pieces.difference(&pieces).any() {
            self.update(pieces, views, ply);
        }

        let halves = &self.stack[ply].halves;
        let us = pos.side_to_move();
        let score = self.net.output(
            &halves[us.index()],
            &halves[(!us).index()],
            pos.occupied().count(),
        );
        score.clamp(1 - MATE_BOUND, MATE_BOUND - 1)
    }

    /// Computes the accumulator of `ply` from the closest one.
    fn update(&mut self, pieces: Pieces, views: [View; 2], ply: usize) {
        // The parent is usually one move away. If it was not evaluated on
        // this path, a sibling or grandparent can be closer.
        let parent = ply.saturating_sub(1);
        let distance = |p: usize| self.stack[p].pieces.difference(&pieces).count();
        let base = if distance(parent) <= ONE_MOVE {
            parent
        } else {
            (ply.saturating_sub(2)..=ply)
                .min_by_key(|&p| distance(p))
                .expect("range is not empty")
        };
        let changes = Changes::between(&self.stack[base].pieces, &pieces);
        for (i, view) in views.into_iter().enumerate() {
            if view != self.stack[base].views[i] {
                let last = &mut self.crossings[i][usize::from(view.flip & 1)];
                let changes = Changes::between(&last.pieces, &pieces);
                let target = &mut self.stack[ply].halves[i];
                apply(self.net, view, &last.half, &changes, target);
                (last.half, last.pieces) = (*target, pieces);
            } else if base == ply {
                // Rare enough (siblings) that a copy of the old values is fine.
                let old = self.stack[ply].halves[i];
                apply(
                    self.net,
                    view,
                    &old,
                    &changes,
                    &mut self.stack[ply].halves[i],
                );
            } else {
                let (before, rest) = self.stack.split_at_mut(ply);
                let target = &mut rest[0].halves[i];
                apply(self.net, view, &before[base].halves[i], &changes, target);
            }
        }
        self.stack[ply].views = views;
        self.stack[ply].pieces = pieces;
    }
}

impl Default for Evaluator {
    fn default() -> Evaluator {
        Evaluator::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_core::movegen::legal_moves;

    fn fresh(pos: &Position) -> Score {
        Evaluator::new().evaluate(pos, 0)
    }

    /// Walks the tree and leaves out some evaluations, as the search does.
    fn walk(evaluator: &mut Evaluator, pos: &Position, ply: usize, depth: u32, count: &mut u32) {
        *count += 1;
        if !count.is_multiple_of(3) {
            assert_eq!(evaluator.evaluate(pos, ply), fresh(pos), "{pos}");
        }
        if depth > 0 {
            for &mv in legal_moves(pos).iter() {
                let mut child = *pos;
                child.make_move(mv);
                walk(evaluator, &child, ply + 1, depth - 1, count);
            }
        }
    }

    #[test]
    fn incremental_updates_match_fresh_evaluation() {
        // Castling, en passant, promotions and Chess960 castling.
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        ];
        // One evaluator for all: leftovers of other positions must not matter.
        let mut evaluator = Evaluator::new();
        let mut count = 0;
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            walk(&mut evaluator, &pos, 0, 2, &mut count);
        }
        assert!(count > 3_000, "{count}");
    }

    #[test]
    fn output_layer_matches_its_definition() {
        // Covers values below, inside and above the clamped range.
        let mut state = 1u32;
        let mut random = |low: i32, high: i32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (low + (state >> 8) as i32 % (high - low + 1)) as i16
        };
        for _ in 0..100 {
            let values: Half = std::array::from_fn(|_| random(-100, 200));
            let weights: Half = std::array::from_fn(|_| random(-511, 511));
            let exact: i32 = (values.iter().zip(&weights))
                .map(|(&x, &w)| i32::from(x).clamp(0, QA).pow(2) * i32::from(w))
                .sum();
            assert_eq!(plain_screlu_dot(&values, &weights), exact);
            assert_eq!(screlu_dot(&values, &weights), exact);
        }
    }

    #[test]
    fn colour_symmetry() {
        let white = "r3k2r/8/2n5/8/8/5N2/PP6/R3K3 w - - 0 1";
        let black = "r3k3/pp6/5n2/8/8/2N5/8/R3K2R b - - 0 1";
        let eval = |fen| fresh(&Position::from_fen(fen).unwrap());
        assert_eq!(eval(white), eval(black));
    }

    #[test]
    fn network_knows_material() {
        let eval = |fen| fresh(&Position::from_fen(fen).unwrap());
        let start = eval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert!(start.abs() < 100, "{start}");
        let queen_up = eval("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert!(queen_up > 400, "{queen_up}");
    }

    #[test]
    fn insufficient_material_is_a_draw() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1").unwrap();
        assert_eq!(fresh(&pos), DRAW);
    }
}
