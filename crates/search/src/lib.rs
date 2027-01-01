//! Search, evaluation and time management. Free of I/O: progress is
//! reported through a callback, so front ends decide on the output format.

mod correction;
mod huge_pages;
pub mod limits;
pub mod nnue;
mod ordering;
pub mod params;
mod prediction;
pub mod score;
mod search;
mod see;
pub mod tt;

pub use limits::SearchLimits;
pub use search::{Memory, STACK_SIZE, SearchInfo, SearchResult, search};
pub use tt::TranspositionTable;
