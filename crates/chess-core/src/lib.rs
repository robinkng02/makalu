//! Chess rules core: board representation, legal move generation, FEN and perft.
//!
//! Supports standard chess and Chess960 through one code path.

pub mod attacks;
pub mod bitboard;
pub mod fen;
pub mod movegen;
pub mod moves;
mod notation;
pub mod perft;
pub mod position;
pub mod types;
mod zobrist;

pub use bitboard::Bitboard;
pub use fen::{FenError, START_FEN};
pub use moves::{Move, MoveList};
pub use position::Position;
pub use types::{CastleSide, CastlingRights, Color, Piece, PieceType, Square};
