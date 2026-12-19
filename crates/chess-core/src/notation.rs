//! Parsing moves in UCI notation.

use crate::movegen::legal_moves;
use crate::moves::Move;
use crate::position::Position;
use crate::types::{PieceType, Square};

impl Position {
    /// Resolves a UCI move string (`e2e4`, `e7e8q`) to a legal move.
    ///
    /// Castling is accepted as king-takes-rook (`e1h1`) always, and as
    /// king-to-destination (`e1g1`) unless `chess960` is set, where that form
    /// would be ambiguous with a normal king step. Returns `None` for
    /// malformed or illegal moves.
    pub fn parse_uci_move(&self, text: &str, chess960: bool) -> Option<Move> {
        let from: Square = text.get(0..2)?.parse().ok()?;
        let to: Square = text.get(2..4)?.parse().ok()?;
        let promotion = match text.len() {
            4 => None,
            5 => match PieceType::from_char(text[4..].chars().next()?)? {
                p
                @ (PieceType::Knight | PieceType::Bishop | PieceType::Rook | PieceType::Queen) => {
                    Some(p)
                }
                _ => return None,
            },
            _ => return None,
        };

        let moves = legal_moves(self);
        let exact = moves
            .iter()
            .copied()
            .find(|m| m.from() == from && m.to() == to && m.promotion() == promotion);
        if exact.is_some() || chess960 {
            return exact;
        }
        moves
            .iter()
            .copied()
            .find(|m| m.is_castle() && m.from() == from && m.castle_king_destination() == to)
    }
}

#[cfg(test)]
mod tests {
    use crate::position::Position;

    #[test]
    fn parses_standard_and_castling_forms() {
        let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let short = pos.parse_uci_move("e1g1", false).unwrap();
        assert!(short.is_castle());
        assert_eq!(pos.parse_uci_move("e1h1", false), Some(short));
        assert_eq!(pos.parse_uci_move("e1h1", true), Some(short));
        assert_eq!(pos.parse_uci_move("e1g1", true), None);

        let start = Position::startpos();
        assert!(start.parse_uci_move("e2e4", false).is_some());
        assert!(start.parse_uci_move("e2e5", false).is_none());
        assert!(start.parse_uci_move("e2", false).is_none());
        assert!(start.parse_uci_move("e2e4k", false).is_none());
        assert!(start.parse_uci_move("ä2e4", false).is_none());
    }

    #[test]
    fn chess960_king_step_is_not_castling() {
        // King f1, rook h1: "f1g1" is a plain king move, "f1h1" castles.
        let pos = Position::from_fen("6k1/8/8/8/8/8/8/5K1R w H - 0 1").unwrap();
        let step = pos.parse_uci_move("f1g1", true).unwrap();
        assert!(!step.is_castle());
        assert!(pos.parse_uci_move("f1h1", true).unwrap().is_castle());
    }
}
