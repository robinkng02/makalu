//! Move ordering.
//!
//! Good ordering is what makes alpha-beta efficient: the earlier the best
//! move is searched, the more of the remaining tree is cut off.
//!
//! Current scheme: the transposition-table move first, then captures and
//! promotions ordered by MVV-LVA (most valuable victim, then least valuable
//! attacker), then the two killer moves of the ply, then the remaining quiet
//! moves by history score, then captures that lose material, then
//! under-promotions.

use chess_core::moves::MAX_MOVES;
use chess_core::{Color, Move, MoveList, PieceType, Position};

use crate::see::see_ge;

const TT_MOVE: i32 = i32::MAX;
/// Noisy moves sort above quiet moves unless they lose material.
const NOISY_BASE: i32 = 1 << 20;
/// Moves losing noisy moves below all quiets, but above under-promotions.
const LOSING_PENALTY: i32 = 2 * NOISY_BASE;
/// Killers sort below noisy moves and above any history score.
const KILLER_BASE: i32 = 1 << 19;
const UNDERPROMOTION: i32 = -NOISY_BASE;

/// Bound of the history scores; the gravity update never leaves it.
const MAX_HISTORY: i32 = 16_384;

/// Butterfly history: how often a quiet move (by side, from, to) caused a
/// beta cutoff, weighted by depth and decayed by failures.
pub(crate) struct History(Box<[[[i16; 64]; 64]; 2]>);

impl History {
    pub(crate) fn new() -> History {
        History(Box::new([[[0; 64]; 64]; 2]))
    }

    fn get(&self, side: Color, mv: Move) -> i32 {
        i32::from(self.0[side.index()][mv.from().index()][mv.to().index()])
    }

    /// Rewards `best`, which caused a cutoff at `depth`, and penalises the
    /// quiet moves searched before it.
    pub(crate) fn update(&mut self, side: Color, best: Move, failed: &[Move], depth: i32) {
        let bonus = (150 * depth).min(1_500);
        self.apply(side, best, bonus);
        for &mv in failed {
            self.apply(side, mv, -bonus);
        }
    }

    /// Gravity update: the closer an entry is to the bound, the smaller the
    /// step towards it, so `|entry| <= MAX_HISTORY` always holds.
    fn apply(&mut self, side: Color, mv: Move, bonus: i32) {
        let entry = &mut self.0[side.index()][mv.from().index()][mv.to().index()];
        let value = i32::from(*entry);
        let value = value + bonus - value * bonus.abs() / MAX_HISTORY;
        *entry = value as i16;
    }
}

/// Quiet moves that recently caused a beta cutoff at the same ply.
pub(crate) type Killers = [Move; 2];

/// Records a quiet cutoff move as the newest killer.
pub(crate) fn push_killer(killers: &mut Killers, mv: Move) {
    if killers[0] != mv {
        killers[1] = killers[0];
        killers[0] = mv;
    }
}

/// Moves that are neither captures nor promotions.
pub(crate) const fn is_quiet(mv: Move) -> bool {
    !mv.is_capture() && !mv.is_promotion()
}

/// Ordering value per piece type (pawn … king).
const ORDER_VALUE: [i32; 6] = [1, 3, 3, 5, 9, 0];

/// Hands out moves best-first, sorting lazily (selection sort): after a
/// beta cutoff the remaining moves are never sorted. Whether a noisy move
/// loses material is likewise only determined when its turn comes.
pub(crate) struct MovePicker<'a> {
    pos: &'a Position,
    moves: MoveList,
    scores: [i32; MAX_MOVES],
    next: usize,
    skip_losing: bool,
}

impl<'a> MovePicker<'a> {
    /// `tt_move` (or `Move::NULL`) is searched first if it is in `moves`.
    pub(crate) fn new(
        pos: &'a Position,
        moves: MoveList,
        tt_move: Move,
        killers: &Killers,
        history: &History,
    ) -> MovePicker<'a> {
        let side = pos.side_to_move();
        let mut scores = [0; MAX_MOVES];
        for (score, &mv) in scores.iter_mut().zip(moves.iter()) {
            *score = if mv == tt_move {
                TT_MOVE
            } else if !is_quiet(mv) {
                score_move(pos, mv)
            } else if mv == killers[0] {
                KILLER_BASE + 1
            } else if mv == killers[1] {
                KILLER_BASE
            } else {
                history.get(side, mv)
            };
        }
        MovePicker {
            pos,
            moves,
            scores,
            next: 0,
            skip_losing: false,
        }
    }

    /// Drops captures that lose material instead of handing them out last.
    pub(crate) fn skip_losing_captures(mut self, skip: bool) -> MovePicker<'a> {
        self.skip_losing = skip;
        self
    }
}

impl Iterator for MovePicker<'_> {
    type Item = Move;

    fn next(&mut self) -> Option<Move> {
        let len = self.moves.len();
        while self.next < len {
            let mut best = self.next;
            for i in self.next + 1..len {
                if self.scores[i] > self.scores[best] {
                    best = i;
                }
            }
            let (mv, score) = (self.moves[best], self.scores[best]);
            let losing = (NOISY_BASE..TT_MOVE).contains(&score) && !see_ge(self.pos, mv, 0);
            if losing && !self.skip_losing {
                self.scores[best] -= LOSING_PENALTY;
                continue;
            }
            self.moves.swap(self.next, best);
            self.scores.swap(self.next, best);
            self.next += 1;
            if !losing {
                return Some(mv);
            }
        }
        None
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

    const NO_KILLERS: Killers = [Move::NULL; 2];

    #[test]
    fn picker_yields_every_move_once_and_losing_captures_last() {
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let moves = legal_moves(&pos);
        let picked: Vec<Move> = MovePicker::new(
            &pos,
            moves.clone(),
            Move::NULL,
            &NO_KILLERS,
            &History::new(),
        )
        .collect();
        assert_eq!(picked.len(), moves.len());
        for mv in moves.iter() {
            assert!(picked.contains(mv));
        }
        let scores: Vec<i32> = picked
            .iter()
            .map(|&m| {
                let losing = !is_quiet(m) && !see_ge(&pos, m, 0);
                score_move(&pos, m) - if losing { LOSING_PENALTY } else { 0 }
            })
            .collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
        assert!(scores.last().unwrap() < &0);

        let winning = scores.iter().filter(|&&s| s >= 0).count();
        let kept = MovePicker::new(&pos, moves, Move::NULL, &NO_KILLERS, &History::new())
            .skip_losing_captures(true)
            .count();
        assert_eq!(kept, winning);
    }

    #[test]
    fn tt_move_comes_first() {
        let pos = Position::startpos();
        let tt_move = pos.parse_uci_move("g2g3", false).unwrap();
        let first = MovePicker::new(
            &pos,
            legal_moves(&pos),
            tt_move,
            &NO_KILLERS,
            &History::new(),
        )
        .next();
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

    #[test]
    fn quiet_order_is_killers_then_history_below_captures() {
        let pos = Position::from_fen("4k3/8/8/3r4/8/8/8/3QK3 w - - 0 1").unwrap();
        let mv = |uci: &str| pos.parse_uci_move(uci, false).unwrap();
        let mut history = History::new();
        history.update(Color::White, mv("d1a4"), &[], 10);
        let killers = [mv("d1h5"), mv("e1f2")];
        let picked: Vec<Move> =
            MovePicker::new(&pos, legal_moves(&pos), Move::NULL, &killers, &history).collect();
        assert_eq!(
            &picked[..4],
            &[mv("d1d5"), mv("d1h5"), mv("e1f2"), mv("d1a4")]
        );
    }

    #[test]
    fn history_stays_bounded_and_rewards_and_penalises() {
        let pos = Position::startpos();
        let (good, bad) = (
            pos.parse_uci_move("e2e4", false).unwrap(),
            pos.parse_uci_move("a2a3", false).unwrap(),
        );
        let mut history = History::new();
        for _ in 0..1_000 {
            history.update(Color::White, good, &[bad], 20);
        }
        assert!((MAX_HISTORY - 1_500..=MAX_HISTORY).contains(&history.get(Color::White, good)));
        assert!((-MAX_HISTORY..=-MAX_HISTORY + 1_500).contains(&history.get(Color::White, bad)));
        assert_eq!(history.get(Color::Black, good), 0);
    }

    #[test]
    fn killer_push_keeps_two_distinct_moves() {
        let pos = Position::startpos();
        let (a, b) = (
            pos.parse_uci_move("e2e4", false).unwrap(),
            pos.parse_uci_move("d2d4", false).unwrap(),
        );
        let mut killers = NO_KILLERS;
        push_killer(&mut killers, a);
        push_killer(&mut killers, a);
        assert_eq!(killers, [a, Move::NULL]);
        push_killer(&mut killers, b);
        assert_eq!(killers, [b, a]);
    }
}
