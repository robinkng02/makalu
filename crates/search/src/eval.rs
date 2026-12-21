//! Hand-crafted static evaluation: tapered material and piece-square terms.
//!
//! Every term has a middlegame and an endgame value; the two are blended by
//! game phase (remaining non-pawn material). The piece-square tables are
//! derived from a few simple principles (centralisation, pawn advancement,
//! king shelter) rather than copied tables. The values are starting points
//! for tuning on self-play data and will later be replaced by NNUE.

use chess_core::{Color, PieceType, Position, Square};

use crate::score::{DRAW, Score};

/// A middlegame/endgame value pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct S {
    mg: i16,
    eg: i16,
}

const fn s(mg: i16, eg: i16) -> S {
    S { mg, eg }
}

const MATERIAL: [S; 6] = [
    s(90, 120),  // pawn
    s(320, 300), // knight
    s(330, 320), // bishop
    s(470, 530), // rook
    s(950, 960), // queen
    s(0, 0),     // king
];

const BISHOP_PAIR: S = s(30, 50);

/// Phase contribution per piece type; 24 = all pieces on the board.
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;

/// Chebyshev distance to the four centre squares: 0 (centre) … 3 (edge).
const fn center_distance(file: usize, rank: usize) -> usize {
    let df = if file < 4 { 3 - file } else { file - 4 };
    let dr = if rank < 4 { 3 - rank } else { rank - 4 };
    if df > dr { df } else { dr }
}

/// Positional bonus for a white piece of type `pt` on (file, rank).
const fn positional(pt: usize, file: usize, rank: usize) -> S {
    let cd = center_distance(file, rank);
    match pt {
        // Pawns: advance, prefer the centre files, avoid rim pawns early.
        0 => {
            const MG_RANK: [i16; 8] = [0, 0, 2, 8, 18, 30, 45, 0];
            const EG_RANK: [i16; 8] = [0, 0, 5, 15, 30, 55, 90, 0];
            const MG_FILE: [i16; 8] = [-5, 0, 5, 12, 12, 5, 0, -5];
            let file_bonus = if rank >= 2 { MG_FILE[file] } else { 0 };
            s(MG_RANK[rank] + file_bonus, EG_RANK[rank])
        }
        // Knights: strongly centralising, bad on the rim.
        1 => {
            const MG: [i16; 4] = [25, 12, -5, -30];
            const EG: [i16; 4] = [20, 10, -5, -25];
            s(MG[cd], EG[cd])
        }
        2 => {
            const MG: [i16; 4] = [12, 8, 0, -10];
            const EG: [i16; 4] = [10, 5, 0, -10];
            s(MG[cd], EG[cd])
        }
        // Rooks: seventh rank, slight preference for central files.
        3 => {
            let seventh = if rank == 6 { s(20, 15) } else { s(0, 0) };
            let central = if file == 3 || file == 4 { 5 } else { 0 };
            s(seventh.mg + central, seventh.eg)
        }
        4 => {
            const MG: [i16; 4] = [4, 2, 0, -5];
            const EG: [i16; 4] = [15, 8, 0, -12];
            s(MG[cd], EG[cd])
        }
        // King: sheltered on the back rank in the middlegame, active in the endgame.
        _ => {
            const MG_FILE: [i16; 8] = [15, 25, 5, -10, -10, 5, 25, 15];
            const EG: [i16; 4] = [35, 20, 0, -30];
            s(MG_FILE[file] - 25 * rank as i16, EG[cd])
        }
    }
}

/// Material plus positional value, from White's point of view (a1 = 0).
const PIECE_SQUARE: [[S; 64]; 6] = {
    let mut table = [[S { mg: 0, eg: 0 }; 64]; 6];
    let mut pt = 0;
    while pt < 6 {
        let mut sq = 0;
        while sq < 64 {
            let p = positional(pt, sq % 8, sq / 8);
            table[pt][sq] = s(MATERIAL[pt].mg + p.mg, MATERIAL[pt].eg + p.eg);
            sq += 1;
        }
        pt += 1;
    }
    table
};

/// Static evaluation in centipawns from the side to move's point of view.
pub fn evaluate(pos: &Position) -> Score {
    if is_insufficient_material(pos) {
        return DRAW;
    }

    let (mut mg, mut eg, mut phase) = (0i32, 0i32, 0i32);
    for color in Color::ALL {
        let sign = if color == Color::White { 1 } else { -1 };
        for pt in PieceType::ALL {
            let pieces = pos.pieces_of(color, pt);
            phase += PHASE_WEIGHT[pt.index()] * pieces.count() as i32;
            for sq in pieces {
                let v = PIECE_SQUARE[pt.index()][relative(color, sq)];
                mg += sign * i32::from(v.mg);
                eg += sign * i32::from(v.eg);
            }
        }
        if pos.pieces_of(color, PieceType::Bishop).more_than_one() {
            mg += sign * i32::from(BISHOP_PAIR.mg);
            eg += sign * i32::from(BISHOP_PAIR.eg);
        }
    }

    // Promotions can push the phase above its maximum.
    let phase = phase.min(MAX_PHASE);
    let score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
    match pos.side_to_move() {
        Color::White => score,
        Color::Black => -score,
    }
}

/// Square index as seen from `color`'s side (Black's squares are mirrored).
#[inline(always)]
fn relative(color: Color, sq: Square) -> usize {
    match color {
        Color::White => sq.index(),
        Color::Black => sq.index() ^ 56,
    }
}

/// No side can force mate: kings plus at most one minor piece each.
pub fn is_insufficient_material(pos: &Position) -> bool {
    let heavy =
        pos.pieces(PieceType::Pawn) | pos.pieces(PieceType::Rook) | pos.pieces(PieceType::Queen);
    if heavy.any() {
        return false;
    }
    let minors = pos.pieces(PieceType::Knight) | pos.pieces(PieceType::Bishop);
    Color::ALL
        .iter()
        .all(|&c| !(minors & pos.color(c)).more_than_one())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Colour-flipped FEN: mirrored ranks, swapped case and side to move.
    fn mirror(fen: &str) -> String {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        let swap = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c.is_ascii_uppercase() {
                        c.to_ascii_lowercase()
                    } else {
                        c.to_ascii_uppercase()
                    }
                })
                .collect()
        };
        let board: Vec<String> = fields[0].split('/').rev().map(swap).collect();
        let side = if fields[1] == "w" { "b" } else { "w" };
        format!("{} {side} - - 0 1", board.join("/"))
    }

    fn eval(fen: &str) -> Score {
        evaluate(&Position::from_fen(fen).unwrap())
    }

    #[test]
    fn evaluation_is_colour_symmetric() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "4k3/8/8/3q4/8/8/3R4/4K3 b - - 0 1",
        ] {
            assert_eq!(eval(fen), eval(&mirror(fen)), "{fen}");
        }
    }

    #[test]
    fn start_position_is_balanced() {
        assert_eq!(eval(chess_core::START_FEN), 0);
    }

    #[test]
    fn insufficient_material_is_draw() {
        assert_eq!(eval("8/8/4k3/8/8/2N5/8/4K3 w - - 0 1"), DRAW);
        assert_eq!(eval("8/8/4k3/5b2/8/2N5/8/4K3 w - - 0 1"), DRAW);
        assert_ne!(eval("8/8/4k3/8/8/2N5/3P4/4K3 w - - 0 1"), DRAW);
    }

    #[test]
    fn principles_hold() {
        // Centralised knight beats a rim knight (pawn added: K+N vs K is a draw).
        assert!(eval("4k3/7p/8/8/3N4/8/8/4K3 w - - 0 1") > eval("4k3/7p/8/8/8/8/8/N3K3 w - - 0 1"));
        // An advanced passed pawn is worth more than one at home.
        assert!(eval("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1") > eval("4k3/8/8/8/8/8/1P6/4K3 w - - 0 1"));
        // Castled king beats a king walking up the board in the middlegame.
        let castled = "rnbq1rk1/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1RK1 w - - 0 1";
        let walking = "rnbq1rk1/pppppppp/8/8/8/4K3/PPPPPPPP/RNBQ1R2 w - - 0 1";
        assert!(eval(castled) > eval(walking));
    }
}
