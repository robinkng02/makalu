//! FEN parsing and formatting.
//!
//! Castling accepts standard (`KQkq`), X-FEN and Shredder-FEN (`HAha`) notation,
//! so Chess960 positions load the same way as standard ones. Output uses
//! X-FEN: `K`/`Q` for the outermost rook, a file letter otherwise.

use std::error::Error;
use std::fmt::{self, Write as _};

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{CastleSide, Color, Piece, PieceType, Square};
use crate::zobrist::KEYS;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    MissingBoard,
    MissingSideToMove,
    InvalidBoard(String),
    InvalidSideToMove(String),
    InvalidCastling(String),
    InvalidEnPassant(String),
    InvalidCounter(String),
    IllegalPosition(&'static str),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FenError::MissingBoard => f.write_str("missing piece placement field"),
            FenError::MissingSideToMove => f.write_str("missing side-to-move field"),
            FenError::InvalidBoard(s) => write!(f, "invalid piece placement: {s}"),
            FenError::InvalidSideToMove(s) => write!(f, "invalid side to move: '{s}'"),
            FenError::InvalidCastling(s) => write!(f, "invalid castling field: {s}"),
            FenError::InvalidEnPassant(s) => write!(f, "invalid en-passant field: {s}"),
            FenError::InvalidCounter(s) => write!(f, "invalid move counter: '{s}'"),
            FenError::IllegalPosition(s) => write!(f, "illegal position: {s}"),
        }
    }
}

impl Error for FenError {}

impl Position {
    /// Parses a FEN string. Missing castling, en-passant and counter fields
    /// default to `- - 0 1`.
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let mut fields = fen.split_ascii_whitespace();
        let board = fields.next().ok_or(FenError::MissingBoard)?;
        let side = fields.next().ok_or(FenError::MissingSideToMove)?;
        let castling = fields.next().unwrap_or("-");
        let en_passant = fields.next().unwrap_or("-");
        let halfmove = fields.next().unwrap_or("0");
        let fullmove = fields.next().unwrap_or("1");

        let mut pos = Position::empty();
        parse_board(&mut pos, board)?;

        pos.side = match side {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError::InvalidSideToMove(side.to_owned())),
        };
        if pos.side == Color::Black {
            pos.hash ^= KEYS.side;
        }

        for color in Color::ALL {
            if pos.pieces_of(color, PieceType::King).count() != 1 {
                return Err(FenError::IllegalPosition(
                    "each side needs exactly one king",
                ));
            }
        }
        if (pos.pieces(PieceType::Pawn) & (Bitboard::RANK_1 | Bitboard::RANK_8)).any() {
            return Err(FenError::IllegalPosition("pawn on first or last rank"));
        }

        parse_castling(&mut pos, castling)?;
        parse_en_passant(&mut pos, en_passant)?;

        pos.halfmove_clock = halfmove
            .parse()
            .map_err(|_| FenError::InvalidCounter(halfmove.to_owned()))?;
        pos.fullmove_number = fullmove
            .parse::<u16>()
            .map_err(|_| FenError::InvalidCounter(fullmove.to_owned()))?
            .max(1);

        let us = pos.side;
        if pos.is_attacked_by(pos.king_square(!us), us, pos.occupied()) {
            return Err(FenError::IllegalPosition("side not to move is in check"));
        }
        pos.checkers = pos.attackers_to(pos.king_square(us), pos.occupied()) & pos.color(!us);
        if pos.checkers.count() > 2 {
            return Err(FenError::IllegalPosition("more than two checkers"));
        }

        debug_assert!(
            pos.check_invariants().is_ok(),
            "{:?}",
            pos.check_invariants()
        );
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::with_capacity(90);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.piece_on(Square::new(file, rank)) {
                    Some(piece) => {
                        if empty > 0 {
                            let _ = write!(fen, "{empty}");
                            empty = 0;
                        }
                        fen.push(piece.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                let _ = write!(fen, "{empty}");
            }
            if rank > 0 {
                fen.push('/');
            }
        }

        fen.push_str(if self.side == Color::White {
            " w "
        } else {
            " b "
        });

        let len_before = fen.len();
        for color in Color::ALL {
            for side in CastleSide::ALL {
                if let Some(rook) = self.castling_rook(color, side) {
                    let c = if self.is_outermost_rook(color, side, rook) {
                        if side == CastleSide::King { 'k' } else { 'q' }
                    } else {
                        (b'a' + rook.file()) as char
                    };
                    fen.push(if color == Color::White {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    });
                }
            }
        }
        if fen.len() == len_before {
            fen.push('-');
        }

        match self.en_passant {
            Some(sq) => {
                let _ = write!(fen, " {sq}");
            }
            None => fen.push_str(" -"),
        }
        let _ = write!(fen, " {} {}", self.halfmove_clock, self.fullmove_number);
        fen
    }

    /// No other own rook stands further out on the back rank on that side.
    fn is_outermost_rook(&self, color: Color, side: CastleSide, rook: Square) -> bool {
        let rooks = self.pieces_of(color, PieceType::Rook) & Bitboard::rank(rook.rank());
        rooks.into_iter().all(|r| match side {
            CastleSide::King => r.file() <= rook.file(),
            CastleSide::Queen => r.file() >= rook.file(),
        })
    }
}

fn parse_board(pos: &mut Position, board: &str) -> Result<(), FenError> {
    let rows: Vec<&str> = board.split('/').collect();
    if rows.len() != 8 {
        return Err(FenError::InvalidBoard(format!(
            "expected 8 ranks, found {}",
            rows.len()
        )));
    }
    for (i, row) in rows.iter().enumerate() {
        let rank = 7 - i as u8;
        let mut file = 0u8;
        for c in row.chars() {
            if let Some(skip) = c.to_digit(10).filter(|d| (1..=8).contains(d)) {
                file += skip as u8;
            } else {
                let piece = Piece::from_char(c)
                    .ok_or_else(|| FenError::InvalidBoard(format!("unknown piece '{c}'")))?;
                if file >= 8 {
                    return Err(FenError::InvalidBoard(format!(
                        "rank {} too long",
                        rank + 1
                    )));
                }
                let sq = Square::new(file, rank);
                pos.board[sq.index()] = Some(piece);
                pos.pieces[piece.piece_type().index()] |= sq.bb();
                pos.colors[piece.color().index()] |= sq.bb();
                pos.hash ^= KEYS.piece(piece, sq);
                file += 1;
            }
            if file > 8 {
                return Err(FenError::InvalidBoard(format!(
                    "rank {} too long",
                    rank + 1
                )));
            }
        }
        if file != 8 {
            return Err(FenError::InvalidBoard(format!(
                "rank {} has {file} files",
                rank + 1
            )));
        }
    }
    Ok(())
}

fn parse_castling(pos: &mut Position, field: &str) -> Result<(), FenError> {
    if field == "-" {
        return Ok(());
    }
    for c in field.chars() {
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        let back_rank = if color == Color::White { 0 } else { 7 };
        let king = pos.king_square(color);
        if king.rank() != back_rank {
            return Err(FenError::InvalidCastling(format!(
                "'{c}': king not on back rank"
            )));
        }
        let rooks = pos.pieces_of(color, PieceType::Rook) & Bitboard::rank(back_rank);
        let rook = match c.to_ascii_lowercase() {
            'k' => rooks.into_iter().filter(|r| r.file() > king.file()).max(),
            'q' => rooks.into_iter().filter(|r| r.file() < king.file()).min(),
            f @ 'a'..='h' => {
                let sq = Square::new(f as u8 - b'a', back_rank);
                rooks.contains(sq).then_some(sq)
            }
            _ => {
                return Err(FenError::InvalidCastling(format!(
                    "unknown character '{c}'"
                )));
            }
        }
        .ok_or_else(|| FenError::InvalidCastling(format!("'{c}': no matching rook")))?;
        if rook.file() == king.file() {
            return Err(FenError::InvalidCastling(format!(
                "'{c}': rook on king file"
            )));
        }
        let side = if rook.file() > king.file() {
            CastleSide::King
        } else {
            CastleSide::Queen
        };
        if pos.castling.has(color, side) {
            return Err(FenError::InvalidCastling(format!("'{c}': duplicate right")));
        }
        pos.castling.set(color, side);
        pos.castle_rooks[color.index()][side.index()] = rook;
    }
    pos.hash ^= KEYS.castling(pos.castling);
    Ok(())
}

fn parse_en_passant(pos: &mut Position, field: &str) -> Result<(), FenError> {
    if field == "-" {
        return Ok(());
    }
    let ep: Square = field
        .parse()
        .map_err(|()| FenError::InvalidEnPassant(format!("'{field}' is not a square")))?;
    let us = pos.side;
    let (ep_rank, step): (u8, i8) = if us == Color::White { (5, -8) } else { (2, 8) };
    if ep.rank() != ep_rank {
        return Err(FenError::InvalidEnPassant(format!(
            "{ep} is on the wrong rank"
        )));
    }
    let pushed = ep.offset(step);
    let origin = ep.offset(-step);
    if pos.piece_on(pushed) != Some(Piece::new(!us, PieceType::Pawn))
        || pos.piece_on(ep).is_some()
        || pos.piece_on(origin).is_some()
    {
        return Err(FenError::InvalidEnPassant(format!(
            "{ep} does not follow a double push"
        )));
    }
    // Only record it when a capture is pseudo-legally possible (canonical form).
    if (attacks::pawn(!us, ep) & pos.pieces_of(us, PieceType::Pawn)).any() {
        pos.en_passant = Some(ep);
        pos.hash ^= KEYS.en_passant(ep);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
            "8/8/8/8/8/8/8/K6k b - - 99 120",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            // X-FEN writes the outermost rook on each side as K/Q.
            let expected = fen.replace("HFhf", "KQkq");
            assert_eq!(pos.to_fen(), expected);
        }
    }

    #[test]
    fn shredder_and_xfen_are_equivalent() {
        let a = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1").unwrap();
        let b = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!(a.hash(), b.hash());
        assert_eq!(a.to_fen(), b.to_fen());
    }

    #[test]
    fn non_capturable_en_passant_is_dropped() {
        let pos =
            Position::from_fen("rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR w KQkq e3 0 1");
        assert!(pos.is_err(), "e3 with white to move is the wrong rank");
        let pos = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
            .unwrap();
        assert_eq!(pos.en_passant(), None);
        assert_eq!(pos.hash(), pos.compute_hash());
    }

    #[test]
    fn rejects_invalid_input() {
        for fen in [
            "",
            "8/8/8/8/8/8/8/8 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
            "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e4 0 1",
            "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
            "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - x 1",
        ] {
            assert!(Position::from_fen(fen).is_err(), "accepted: {fen}");
        }
    }
}
