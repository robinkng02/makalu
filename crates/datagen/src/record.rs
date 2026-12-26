//! Binary format of one training position (32 bytes, little endian).
//!
//! | Bytes | Content |
//! |---|---|
//! | 0..8 | occupied squares |
//! | 8..24 | one nibble per occupied square in ascending order: piece type (0 pawn … 5 king), +8 for the opponent |
//! | 24..26 | search score in centipawns (`i16`) |
//! | 26 | game result: 0 loss, 1 draw, 2 win |
//! | 27 | 1 if re-evaluation found a tactical best move, else 0 |
//! | 28..30 | game ply (`u16`) |
//! | 30..32 | reserved |
//!
//! Everything is stored from the side to move's point of view: with Black to
//! move the board is flipped vertically, so the network never needs to know
//! which colour it plays.

use chess_core::{Color, Position, Square};

pub const RECORD_SIZE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Loss = 0,
    Draw = 1,
    Win = 2,
}

impl Outcome {
    pub const fn flipped(self) -> Outcome {
        match self {
            Outcome::Loss => Outcome::Win,
            Outcome::Draw => Outcome::Draw,
            Outcome::Win => Outcome::Loss,
        }
    }
}

/// `score` and `outcome` are from the side to move's point of view.
pub fn encode(pos: &Position, score: i16, outcome: Outcome, ply: u16) -> [u8; RECORD_SIZE] {
    let us = pos.side_to_move();
    let flip = if us == Color::White { 0 } else { 56 };
    let mut occupied = 0u64;
    let mut record = [0; RECORD_SIZE];
    let mut count = 0;
    for index in 0..64u8 {
        let Some(piece) = pos.piece_on(Square::from_index_masked(index ^ flip)) else {
            continue;
        };
        occupied |= 1 << index;
        let nibble = piece.piece_type() as u8 | if piece.color() == us { 0 } else { 8 };
        record[8 + count / 2] |= nibble << (4 * (count % 2));
        count += 1;
    }
    record[..8].copy_from_slice(&occupied.to_le_bytes());
    record[24..26].copy_from_slice(&score.to_le_bytes());
    record[26] = outcome as u8;
    record[28..30].copy_from_slice(&ply.to_le_bytes());
    record
}

/// The position of a record with White to move. Castling rights are not
/// stored and are assumed wherever king and rook stand on their squares.
pub fn decode(record: &[u8; RECORD_SIZE]) -> Option<Position> {
    let occupied = u64::from_le_bytes(record[..8].try_into().expect("8 bytes"));
    let mut board = [' '; 64];
    let squares = (0..64).filter(|s| occupied >> s & 1 == 1);
    for (count, square) in squares.enumerate() {
        let nibble = record.get(8 + count / 2)? >> (4 * (count % 2)) & 15;
        let piece = b"pnbrqk".get(usize::from(nibble & 7)).copied()?;
        let own = nibble < 8;
        board[square] = char::from(if own {
            piece.to_ascii_uppercase()
        } else {
            piece
        });
    }

    let mut fen = String::with_capacity(80);
    for rank in board.chunks(8).rev() {
        let mut empty = 0;
        for &piece in rank {
            if piece == ' ' {
                empty += 1;
                continue;
            }
            if empty > 0 {
                fen.push_str(&empty.to_string());
                empty = 0;
            }
            fen.push(piece);
        }
        if empty > 0 {
            fen.push_str(&empty.to_string());
        }
        fen.push('/');
    }
    fen.pop();
    fen.push_str(" w ");
    let rights = [
        (4, 'K', 7, 'R', 'K'),
        (4, 'K', 0, 'R', 'Q'),
        (60, 'k', 63, 'r', 'k'),
        (60, 'k', 56, 'r', 'q'),
    ];
    let before = fen.len();
    for (king_square, king, rook_square, rook, right) in rights {
        if board[king_square] == king && board[rook_square] == rook {
            fen.push(right);
        }
    }
    if fen.len() == before {
        fen.push('-');
    }
    fen.push_str(" - 0 1");
    Position::from_fen(&fen).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_as_documented() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/P7/4K3 w - - 0 1").unwrap();
        let r = encode(&pos, -300, Outcome::Win, 513);
        // Ascending: own king e1, own pawn a2, their king e8.
        let occupied = u64::from_le_bytes(r[..8].try_into().unwrap());
        assert_eq!(occupied, 1 << 4 | 1 << 8 | 1 << 60);
        assert_eq!(r[8..10], [0x05, 0x0D]);
        assert_eq!(i16::from_le_bytes([r[24], r[25]]), -300);
        assert_eq!(r[26], 2);
        assert_eq!(u16::from_le_bytes([r[28], r[29]]), 513);
    }

    #[test]
    fn decoding_reverses_encoding() {
        for fen in [
            "r3k2r/8/2n5/8/8/5N2/PP6/R3K3 w Qkq - 0 1",
            "8/8/4k3/8/2p5/8/B2K4/7q w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let decoded = decode(&encode(&pos, 0, Outcome::Draw, 0)).unwrap();
            assert_eq!(decoded.hash(), pos.hash());
        }
    }

    #[test]
    fn colour_mirrored_positions_encode_identically() {
        let white = Position::from_fen("r3k2r/8/2n5/8/8/5N2/PP6/R3K3 w - - 0 1").unwrap();
        let black = Position::from_fen("r3k3/pp6/5n2/8/8/2N5/8/R3K2R b - - 0 1").unwrap();
        assert_eq!(
            encode(&white, 10, Outcome::Draw, 7),
            encode(&black, 10, Outcome::Draw, 7)
        );
    }
}
