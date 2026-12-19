//! Move ordering.
//!
//! Good ordering is what makes alpha-beta efficient: the earlier the best
//! move is searched, the more of the remaining tree is cut off.
//!
//! Current scheme: the transposition-table move first, then captures and
//! promotions ordered by MVV-LVA (most valuable victim, then least valuable
//! attacker), then quiet moves, then under-promotions.

use chess_core::moves::MAX_MOVES;
use chess_core::{Move, MoveList, PieceType, Position};

const TT_MOVE: i32 = i32::MAX;
/// Noisy moves always sort above quiet moves.
const NOISY_BASE: i32 = 1 << 20;
const UNDERPROMOTION: i32 = -1;

/// Ordering value per piece type (pawn … king).
const ORDER_VALUE: [i32; 6] = [1, 3, 3, 5, 9, 0];

/// Hands out moves best-first, sorting lazily (selection sort): after a
/// beta cutoff the remaining moves are never sorted.
pub(crate) struct MovePicker {
    moves: MoveList,
    scores: [i32; MAX_MOVES],
    next: usize,
}

impl MovePicker {
    /// `tt_move` (or `Move::NULL`) is searched first if it is in `moves`.
    pub(crate) fn new(pos: &Position, moves: MoveList, tt_move: Move) -> MovePicker {
        let mut scores = [0; MAX_MOVES];
        for (score, &mv) in scores.iter_mut().zip(moves.iter()) {
            *score = if mv == tt_move {
                TT_MOVE
            } else {
                score_move(pos, mv)
            };
        }
        MovePicker {
            moves,
            scores,
            next: 0,
        }
    }
}

impl Iterator for MovePicker {
    type Item = Move;

    fn next(&mut self) -> Option<Move> {
        let len = self.moves.len();
        if self.next >= len {
            return None;
        }
        let mut best = self.next;
        for i in self.next + 1..len {
            if self.scores[i] > self.scores[best] {
                best = i;
            }
        }
        self.moves.swap(self.next, best);
        self.scores.swap(self.next, best);
        self.next += 1;
        Some(self.moves[self.next - 1])
    }
}

pub(crate) fn score_move(pos: &Position, mv: Move) -> i32 {
    match mv.promotion() {
        Some(PieceType::Queen) => {}
        Some(_) => return UNDERPROMOTION,
        None if !mv.is_capture() => return 0,
        None => {}
    }
    let victim = if mv.is_en_passant() {
        PieceType::Pawn
    } else {
        pos.piece_on(mv.to())
            .map_or(PieceType::King, |p| p.piece_type())
    };
    let attacker = pos
        .piece_on(mv.from())
        .map_or(PieceType::King, |p| p.piece_type());
    let victim_value = if mv.is_capture() {
        ORDER_VALUE[victim.index()]
    } else {
        0
    };
    let promotion_value = if mv.is_promotion() {
        ORDER_VALUE[PieceType::Queen.index()]
    } else {
        0
    };
    NOISY_BASE + 16 * (victim_value + promotion_value) - ORDER_VALUE[attacker.index()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_core::movegen::legal_moves;

    #[test]
    fn picker_yields_every_move_once_in_score_order() {
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let moves = legal_moves(&pos);
        let picked: Vec<Move> = MovePicker::new(&pos, moves.clone(), Move::NULL).collect();
        assert_eq!(picked.len(), moves.len());
        for mv in moves.iter() {
            assert!(picked.contains(mv));
        }
        let scores: Vec<i32> = picked.iter().map(|&m| score_move(&pos, m)).collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
    }

    #[test]
    fn tt_move_comes_first() {
        let pos = Position::startpos();
        let tt_move = pos.parse_uci_move("g2g3", false).unwrap();
        let first = MovePicker::new(&pos, legal_moves(&pos), tt_move).next();
        assert_eq!(first, Some(tt_move));
    }

    #[test]
    fn mvv_lva_prefers_valuable_victims_and_cheap_attackers() {
        // Pawn and queen can both take the rook on d5.
        let pos = Position::from_fen("4k3/8/8/3r4/2P1p3/8/8/3QK3 w - - 0 1").unwrap();
        let score = |uci: &str| score_move(&pos, pos.parse_uci_move(uci, false).unwrap());
        assert!(score("c4d5") > score("d1d5"));
        assert!(score("d1d5") > score("d1d2"));
        assert_eq!(score("d1d2"), 0);
    }
}
