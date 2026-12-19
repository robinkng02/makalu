//! Search, evaluation and time management. Free of I/O: progress is
//! reported through a callback, so front ends decide on the output format.

pub mod eval;
pub mod limits;
mod ordering;
pub mod score;
mod search;
pub mod tt;

pub use limits::SearchLimits;
pub use search::{SearchInfo, SearchResult, search};
pub use tt::TranspositionTable;
