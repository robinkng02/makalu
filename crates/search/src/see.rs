//! Static exchange evaluation: the material outcome of a capture sequence
//! on one square, without searching.

use chess_core::{Move, PieceType, Position, Square, attacks};

/// Exchange value per piece type (pawn … king). The king is never lost.
const VALUE: [i32; 6] = [100, 300, 300, 500, 900, 0];

const ASCENDING: [PieceType; 6] = [
    PieceType::Pawn,
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
    PieceType::King,
];

/// Whether `mv` gains at least `threshold` if both sides keep capturing on
/// the target square with their least valuable piece and may stop at any
/// time. Pins are ignored.
pub(crate) fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    if mv.is_castle() {
        return threshold <= 0;
    }
    let (from, to) = (mv.from(), mv.to());
    let us = pos.side_to_move();
    let value_on = |sq| {
        pos.piece_on(sq)
            .map_or(0, |p| VALUE[p.piece_type().index()])
    };

    let mut occupied = pos.occupied() & !from.bb() | to.bb();
    let mut gain = value_on(to);
    if mv.is_en_passant() {
        gain = VALUE[PieceType::Pawn.index()];
        occupied &= !Square::new(to.file(), from.rank()).bb();
    }
    let mut at_risk = value_on(from);
    if let Some(promotion) = mv.promotion() {
        gain += VALUE[promotion.index()] - at_risk;
        at_risk = VALUE[promotion.index()];
    }

    let mut balance = gain - threshold;
    if balance < 0 {
        return false;
    }
    // Sufficient even if the moved piece is lost for nothing.
    balance -= at_risk;
    if balance >= 0 {
        return true;
    }

    let queens = pos.pieces(PieceType::Queen);
    let diagonal = pos.pieces(PieceType::Bishop) | queens;
    let orthogonal = pos.pieces(PieceType::Rook) | queens;
    let mut attackers = pos.attackers_to(to, occupied) & occupied;
    // The side to capture next. Whoever cannot or need not go on loses.
    let mut side = !us;
    loop {
        let own = attackers & pos.color(side);
        let Some((piece, candidates)) = ASCENDING
            .iter()
            .map(|&piece| (piece, own & pos.pieces(piece)))
            .find(|(_, candidates)| candidates.any())
        else {
            break;
        };
        // The king may not capture a defended piece.
        if piece == PieceType::King && (attackers & pos.color(!side)).any() {
            break;
        }
        occupied &= !candidates.lsb().bb();
        // Uncover sliders behind the capturing piece.
        if matches!(
            piece,
            PieceType::Pawn | PieceType::Bishop | PieceType::Queen
        ) {
            attackers |= attacks::bishop(to, occupied) & diagonal;
        }
        if matches!(piece, PieceType::Rook | PieceType::Queen) {
            attackers |= attacks::rook(to, occupied) & orthogonal;
        }
        attackers &= occupied;

        side = !side;
        balance = -balance - 1 - VALUE[piece.index()];
        if balance >= 0 {
            break;
        }
    }
    side != us
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_core::movegen::legal_moves;
    use chess_core::{Bitboard, Color};

    fn assert_see(fen: &str, uci: &str, expected: i32) {
        let pos = Position::from_fen(fen).unwrap();
        let mv = pos.parse_uci_move(uci, false).unwrap();
        assert!(see_ge(&pos, mv, expected), "{fen} {uci} < {expected}");
        assert!(!see_ge(&pos, mv, expected + 1), "{fen} {uci} > {expected}");
    }

    #[test]
    fn known_exchanges() {
        // Undefended pawn.
        assert_see(
            "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1",
            "e1e5",
            100,
        );
        // Several attackers with x-rays on both sides.
        assert_see(
            "1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1",
            "d3e5",
            -200,
        );
        // En passant, recaptured by a pawn or not at all.
        assert_see("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 0);
        assert_see("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 100);
        // Promotion, safe and recaptured.
        assert_see("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8q", 800);
        assert_see("1r6/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8q", -100);
        // The king recaptures only what is not defended.
        assert_see("8/8/3k4/4p3/8/8/8/K3R3 w - - 0 1", "e1e5", -400);
        assert_see("8/8/3k4/4p3/8/8/4R3/K3R3 w - - 0 1", "e2e5", 100);
    }

    /// Reference: plain recursive exchange with full recomputation.
    fn best_recapture(pos: &Position, to: Square, side: Color, occ: Bitboard, at_risk: i32) -> i32 {
        let attackers = pos.attackers_to(to, occ) & occ;
        for piece in ASCENDING {
            let candidates = attackers & pos.pieces_of(side, piece);
            if candidates.any() {
                if piece == PieceType::King && (attackers & pos.color(!side)).any() {
                    return 0;
                }
                let occ = occ & !candidates.lsb().bb();
                let reply = best_recapture(pos, to, !side, occ, VALUE[piece.index()]);
                return (at_risk - reply).max(0);
            }
        }
        0
    }

    #[test]
    fn matches_recursive_reference() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        let mut checked = 0;
        for fen in fens {
            let root = Position::from_fen(fen).unwrap();
            for first in legal_moves(&root).iter() {
                let mut pos = root;
                pos.make_move(*first);
                for &mv in legal_moves(&pos).iter() {
                    if mv.is_castle() || mv.is_en_passant() || mv.is_promotion() {
                        continue;
                    }
                    let value = |sq| {
                        pos.piece_on(sq)
                            .map_or(0, |p| VALUE[p.piece_type().index()])
                    };
                    let (from, to) = (mv.from(), mv.to());
                    let occ = pos.occupied() & !from.bb() | to.bb();
                    let reply = best_recapture(&pos, to, !pos.side_to_move(), occ, value(from));
                    let expected = value(to) - reply;
                    assert!(see_ge(&pos, mv, expected), "{pos} {mv:?} {expected}");
                    assert!(!see_ge(&pos, mv, expected + 1), "{pos} {mv:?} {expected}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 3_000, "{checked}");
    }
}
