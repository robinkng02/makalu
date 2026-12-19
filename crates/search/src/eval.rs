//! Static evaluation.
//!
//! Material only for now; milestone 3 replaces it with a tuned hand-crafted
//! evaluation, later with NNUE. The interface (position in, score from the
//! side to move's view out) stays the same.

use chess_core::{Color, PieceType, Position};

use crate::score::Score;

const PIECE_VALUES: [Score; 6] = [100, 300, 320, 500, 900, 0];

pub fn evaluate(pos: &Position) -> Score {
    let mut score = 0;
    for pt in PieceType::ALL {
        let diff = pos.pieces_of(Color::White, pt).count() as Score
            - pos.pieces_of(Color::Black, pt).count() as Score;
        score += diff * PIECE_VALUES[pt.index()];
    }
    match pos.side_to_move() {
        Color::White => score,
        Color::Black => -score,
    }
}
