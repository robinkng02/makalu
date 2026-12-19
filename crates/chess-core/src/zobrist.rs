//! Zobrist hashing keys, generated at compile time from a fixed seed.

use crate::types::{CastlingRights, Piece, Square};

pub(crate) struct Keys {
    pieces: [[u64; 64]; 12],
    castling: [u64; 16],
    en_passant_file: [u64; 8],
    pub(crate) side: u64,
}

impl Keys {
    #[inline(always)]
    pub(crate) fn piece(&self, piece: Piece, sq: Square) -> u64 {
        self.pieces[piece.index()][sq.index()]
    }

    #[inline(always)]
    pub(crate) fn castling(&self, rights: CastlingRights) -> u64 {
        self.castling[rights.index()]
    }

    #[inline(always)]
    pub(crate) fn en_passant(&self, sq: Square) -> u64 {
        self.en_passant_file[sq.file() as usize]
    }
}

/// SplitMix64 step: returns (next state, output).
const fn splitmix(state: u64) -> (u64, u64) {
    let state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (state, z ^ (z >> 31))
}

pub(crate) static KEYS: Keys = {
    let mut state = 0x5EED_C0DE_2026_0001u64;
    let mut keys = Keys {
        pieces: [[0; 64]; 12],
        castling: [0; 16],
        en_passant_file: [0; 8],
        side: 0,
    };
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            let (s, v) = splitmix(state);
            state = s;
            keys.pieces[p][sq] = v;
            sq += 1;
        }
        p += 1;
    }
    // castling[0] stays 0, so a position without rights adds nothing.
    let mut i = 1;
    while i < 16 {
        let (s, v) = splitmix(state);
        state = s;
        keys.castling[i] = v;
        i += 1;
    }
    let mut f = 0;
    while f < 8 {
        let (s, v) = splitmix(state);
        state = s;
        keys.en_passant_file[f] = v;
        f += 1;
    }
    keys.side = splitmix(state).1;
    keys
};
