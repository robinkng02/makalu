//! Perft: exhaustive legal-move tree counting, the reference test for move
//! generation correctness and a stable performance benchmark.

use crate::movegen::legal_moves;
use crate::moves::Move;
use crate::position::Position;

/// Number of leaf nodes at `depth`. Uses bulk counting at depth 1.
pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(pos);
    if depth == 1 {
        return moves.len() as u64;
    }
    moves
        .iter()
        .map(|&mv| {
            let mut child = *pos;
            child.make_move(mv);
            perft(&child, depth - 1)
        })
        .sum()
}

/// Perft split by root move, for locating generator bugs against a reference.
pub fn divide(pos: &Position, depth: u32) -> Vec<(Move, u64)> {
    if depth == 0 {
        return Vec::new();
    }
    legal_moves(pos)
        .iter()
        .map(|&mv| {
            let mut child = *pos;
            child.make_move(mv);
            (mv, perft(&child, depth - 1))
        })
        .collect()
}
