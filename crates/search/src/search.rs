//! Iterative-deepening alpha-beta search (negamax) with quiescence search.
//!
//! Every enhancement is added separately and must prove its value in an
//! SPRT test.

use std::cmp::Reverse;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use chess_core::movegen::{generate_all, generate_noisy, is_legal};
use chess_core::{Move, MoveList, PieceType, Position};

use crate::correction::Correction;
use crate::limits::{Deadlines, SearchLimits};
use crate::nnue::Evaluator;
use crate::ordering::{
    Context, Continuation, History, Keys, Killers, MovePicker, PIECE_SQUARES, continuation,
    is_quiet, moved_piece, push_killer, score_move, threats,
};
use crate::params;
use crate::prediction::{self, Prediction, arrival};
use crate::score::{DRAW, INFINITY, MATE_BOUND, MAX_PLY, Score, mated_in};
use crate::see::see_ge;
use crate::tt::{Bound, TranspositionTable};

/// Progress report after each completed iteration, one for each line.
#[derive(Debug)]
pub struct SearchInfo<'a> {
    pub depth: u32,
    /// Rank of the line from 1 on, if several were asked for.
    pub rank: Option<usize>,
    pub seldepth: usize,
    pub score: Score,
    pub nodes: u64,
    pub elapsed: Duration,
    /// Transposition table fill in permille.
    pub hashfull: u32,
    pub pv: &'a [Move],
}

#[derive(Clone, Copy, Debug)]
pub struct SearchResult {
    /// `Move::NULL` if the root position has no legal moves.
    pub best_move: Move,
    pub score: Score,
    /// The answer expected to the best move, if the search found one.
    pub reply: Option<Move>,
    /// Last fully completed depth.
    pub depth: u32,
    pub nodes: u64,
}

/// Stack size for threads that call [`search`]. A deep line nests well over a
/// hundred calls, each with its move list, so the usual 2 MB are too close.
pub const STACK_SIZE: usize = 16 << 20;

const NO_KILLERS: Killers = [Move::NULL; 2];

/// Marks a ply without static evaluation.
const NO_EVAL: Score = -INFINITY;

/// Shallower nodes are cheap enough to search without the null-move gamble.
const NULL_MOVE_MIN_DEPTH: i32 = 3;

/// From this depth on, a real search has to confirm a null-move cutoff.
const NULL_MOVE_VERIFY_DEPTH: i32 = 12;

/// Aspiration windows: first depth to use them and initial half width.
const ASPIRATION_MIN_DEPTH: i32 = 4;

/// Reverse futility pruning: maximum depth and margin per ply of depth.
const RFP_MAX_DEPTH: i32 = 6;

/// Razoring: maximum depth, and margin = base + per squared ply of depth.
const RAZOR_MAX_DEPTH: i32 = 4;
const RAZOR_BASE: Score = 200;
const RAZOR_MARGIN: Score = 100;

/// Internal iterative reduction: from this depth on, a node without a
/// transposition-table move is searched one ply shallower.
const IIR_MIN_DEPTH: i32 = 4;

/// Futility pruning: maximum depth, and margin = base + per ply of depth.
const FP_MAX_DEPTH: i32 = 6;

/// Pruning of moves that lose material: maximum depth, and tolerated loss
/// per ply of depth for quiet and for noisy moves.
const SEE_MAX_DEPTH: i32 = 6;

/// ProbCut: minimum depth, how far above beta the shallower search must
/// score, and how much shallower it is.
const PROBCUT_MIN_DEPTH: i32 = 5;
const PROBCUT_MARGIN: Score = 180;
const PROBCUT_REDUCTION: i32 = 4;

/// Singular extensions apply from this depth on, if the table entry is at
/// most this much shallower than the node.
const SINGULAR_MIN_DEPTH: i32 = 7;
const SINGULAR_TT_MARGIN: i32 = 3;
/// Margin per ply of depth by which the other moves must be worse, and the
/// further margin for a second ply of extension.
const SINGULAR_MARGIN: Score = 2;
const SINGULAR_DOUBLE_MARGIN: Score = 20;

/// Predicted evaluations: how many times its usual error a prediction is
/// lowered, and the fewest pieces on the board.
const PREDICTION_CAUTION: i32 = 4;
const PREDICTION_MIN_PIECES: u32 = 8;

/// Late move pruning: maximum depth, and quiet moves searched before giving up.
const LMP_MAX_DEPTH: i32 = 5;
fn lmp_threshold(depth: i32) -> usize {
    ((params::lmp_base() + params::lmp_factor() * depth * depth) / 100) as usize
}

/// Late move reductions apply from this depth and (0-based) move index on.
const LMR_MIN_DEPTH: i32 = 3;
const LMR_MIN_MOVES: usize = 3;
/// Most a history score changes a reduction, in hundredths of a ply.
const LMR_HISTORY_MAX: i32 = 200;

/// Late move reductions in hundredths of a ply, growing logarithmically with
/// depth and move index.
struct Reductions([[i16; 64]; 64]);

impl Reductions {
    fn new() -> Reductions {
        let base = f64::from(params::lmr_base());
        let divisor = f64::from(params::lmr_divisor()) / 100.0;
        // Logarithms are slow, and short searches come in great numbers.
        static LOGS: LazyLock<[f64; 64]> =
            LazyLock::new(|| std::array::from_fn(|i| (i as f64).ln()));
        let logs = &*LOGS;
        let mut table = [[0; 64]; 64];
        for (depth, row) in table.iter_mut().enumerate().skip(1) {
            for (index, entry) in row.iter_mut().enumerate().skip(1) {
                *entry = (base + 100.0 * (logs[depth] * logs[index]) / divisor) as i16;
            }
        }
        Reductions(table)
    }

    fn get(&self, depth: i32, index: usize) -> i32 {
        i32::from(self.0[depth.clamp(0, 63) as usize][index.min(63)])
    }
}

/// Moves `mv` to the front, keeping the order of the others.
fn move_to_front(moves: &mut [Move], mv: Move) {
    if let Some(i) = moves.iter().position(|&m| m == mv) {
        moves[..=i].rotate_right(1);
    }
}

/// Weakens an evaluation the less material is left to make something of it,
/// and the closer the fifty-move rule comes. Neutral with about two thirds of
/// the pieces.
fn scaled(pos: &Position, eval: Score) -> Score {
    let count = |piece| pos.pieces(piece).count() as i32;
    let material = 3 * (count(PieceType::Knight) + count(PieceType::Bishop))
        + 5 * count(PieceType::Rook)
        + 9 * count(PieceType::Queen);
    let clock = i32::from(pos.halfmove_clock());
    eval * (160 + material) / 200 * (200 - clock) / 200
}

/// Whether the side to move has a piece other than pawns and king.
fn has_non_pawn_material(pos: &Position) -> bool {
    let pawns_and_kings = pos.pieces(PieceType::Pawn) | pos.pieces(PieceType::King);
    (pos.color(pos.side_to_move()) & !pawns_and_kings).any()
}

/// What the search learns about good moves and evaluation errors. Kept from one move of a game to
/// the next, since most of it stays true.
pub struct Memory {
    history: History,
    correction: Correction,
    /// Nothing it keeps changes a result, but to allocate it for every search
    /// would take a noticeable part of a short one.
    evaluator: Evaluator,
    prediction: Prediction,
}

impl Memory {
    pub fn new() -> Memory {
        Memory {
            history: History::new(),
            correction: Correction::new(),
            evaluator: Evaluator::new(),
            prediction: Prediction::new(),
        }
    }

    /// Forgets everything; for a new game.
    pub fn clear(&mut self) {
        *self = Memory::new();
    }
}

impl Default for Memory {
    fn default() -> Memory {
        Memory::new()
    }
}

/// One of the best root moves with its score.
struct Line {
    pv: Vec<Move>,
    score: Score,
}

/// How often (in nodes) the clock and stop flag are polled.
const POLL_INTERVAL: u64 = 1024;

/// Searches `pos` within `limits`.
///
/// `history` holds the hashes of all game positions before `pos` (oldest
/// first) for repetition detection. Setting `stop` aborts the search; the
/// result of the last completed iteration is returned. `tt` and `memory`
/// persist across the searches of a game; table entries of earlier searches
/// are aged, not cleared.
///
/// `memory` is the memory of this thread. Each of the `helpers` adds a
/// thread that searches the same position on its own; they cooperate only
/// through `tt`, where each finds the results of the others. The limits
/// apply to this thread, which also decides on the move.
#[allow(clippy::too_many_arguments)]
pub fn search(
    pos: &Position,
    history: &[u64],
    limits: &SearchLimits,
    stop: &AtomicBool,
    tt: &TranspositionTable,
    memory: &mut Memory,
    helpers: &mut [Memory],
    report: impl FnMut(&SearchInfo),
) -> SearchResult {
    tt.new_search();
    let helper_nodes = AtomicU64::new(0);
    let helpers_stop = AtomicBool::new(false);
    let mut result = thread::scope(|scope| {
        for memory in helpers {
            let (nodes, stop) = (&helper_nodes, &helpers_stop);
            thread::Builder::new()
                .stack_size(STACK_SIZE)
                .spawn_scoped(scope, move || {
                    let limits = SearchLimits {
                        contempt: limits.contempt,
                        search_moves: limits.search_moves.clone(),
                        multi_pv: limits.multi_pv,
                        ..Default::default()
                    };
                    iterate(pos, history, &limits, stop, tt, memory, nodes, true, |_| {});
                })
                .expect("the system can start a thread");
        }
        let nodes = &helper_nodes;
        let result = iterate(pos, history, limits, stop, tt, memory, nodes, false, report);
        helpers_stop.store(true, Ordering::Relaxed);
        result
    });
    result.nodes += helper_nodes.load(Ordering::Relaxed);
    result
}

/// Iterative deepening of one thread. A helper adds its nodes to
/// `helper_nodes`, the main thread includes them in its reports.
#[allow(clippy::too_many_arguments)]
fn iterate(
    pos: &Position,
    history: &[u64],
    limits: &SearchLimits,
    stop: &AtomicBool,
    tt: &TranspositionTable,
    memory: &mut Memory,
    helper_nodes: &AtomicU64,
    is_helper: bool,
    mut report: impl FnMut(&SearchInfo),
) -> SearchResult {
    let mut searcher = Searcher {
        stop,
        pondering: limits.pondering.as_deref(),
        contempt: limits.contempt,
        shared_nodes: is_helper.then_some(helper_nodes),
        tt,
        node_limit: limits.nodes.unwrap_or(u64::MAX),
        deadlines: limits.deadlines(pos.side_to_move()),
        start: Instant::now(),
        nodes: 0,
        best_move_share: 1.0,
        seldepth: 0,
        aborted: false,
        hash_stack: Vec::with_capacity(history.len() + MAX_PLY),
        pv: PvTable::new(),
        killers: [[Move::NULL; 2]; MAX_PLY],
        history: &mut memory.history,
        correction: &mut memory.correction,
        prediction: &mut memory.prediction,
        arrivals: [prediction::NULL; MAX_PLY],
        played: [Move::NULL; MAX_PLY],
        played_conts: [None; MAX_PLY],
        evals: [NO_EVAL; MAX_PLY],
        excluded: [Move::NULL; MAX_PLY],
        null_move_from: 0,
        root_depth: 0,
        legal_root_moves: 0,
        reductions: Reductions::new(),
        evaluator: &mut memory.evaluator,
    };
    searcher.hash_stack.extend_from_slice(history);

    let mut legal_moves = MoveList::new();
    generate_all(pos, &mut legal_moves);
    searcher.legal_root_moves = legal_moves.len();
    let wanted = |mv: &Move| limits.search_moves.is_empty() || limits.search_moves.contains(mv);
    let mut root_moves: Vec<Move> = legal_moves.iter().copied().filter(wanted).collect();
    let mut result = SearchResult {
        best_move: root_moves.first().copied().unwrap_or(Move::NULL),
        score: if root_moves.is_empty() && pos.in_check() {
            mated_in(0)
        } else {
            DRAW
        },
        reply: None,
        depth: 0,
        nodes: 0,
    };
    if root_moves.is_empty() {
        return result;
    }
    // Initial root order; afterwards the previous best move leads each iteration.
    root_moves.sort_by_key(|&mv| Reverse(score_move(pos, mv)));

    let line_count = limits.multi_pv.clamp(1, root_moves.len());
    // The best lines of the last iteration, best first. Their moves lead the
    // root moves in the same order.
    let mut lines: Vec<Line> = Vec::new();
    let max_depth = limits
        .depth
        .unwrap_or(MAX_PLY as u32 - 1)
        .clamp(1, MAX_PLY as u32 - 1);
    for depth in 1..=max_depth {
        // Search the previous best move first: it keeps the best line stable
        // and makes alpha-beta cut off more.
        move_to_front(&mut root_moves, result.best_move);
        searcher.seldepth = 0;
        searcher.root_depth = depth as usize;
        let previous = std::mem::take(&mut lines);
        let mut finished = depth;
        for index in 0..line_count {
            let moves = &mut root_moves[index..];
            let expected = previous.get(index).map_or(result.score, |line| line.score);
            let best_move_share = searcher.best_move_share;
            let score = searcher.aspiration(pos, moves, depth as i32, expected);
            // The first move is the previous best or the last to exceed a
            // window, so whatever an unfinished search preferred to it is at
            // least as good. Without such a move there is no new score either.
            let (pv, score) = match searcher.pv.line(0) {
                [] => (&moves[..1], expected),
                pv => (pv, score),
            };
            if searcher.aborted && (index > 0 || pv[0] == result.best_move) {
                break;
            }
            if index == 0 {
                finished -= u32::from(searcher.aborted);
            } else {
                // How long to think depends on the best move alone.
                searcher.best_move_share = best_move_share;
            }
            let pv = pv.to_vec();
            // Leaves the move out of the search for the next line.
            move_to_front(moves, pv[0]);
            lines.push(Line { pv, score });
            if searcher.aborted {
                break;
            }
        }
        // A later line can still turn out better.
        lines.sort_by_key(|line| Reverse(line.score));
        for (mv, line) in root_moves.iter_mut().zip(&lines) {
            *mv = line.pv[0];
        }
        let Some(best) = lines.first() else {
            break;
        };
        result = SearchResult {
            best_move: best.pv[0],
            score: best.score,
            reply: best.pv.get(1).copied(),
            depth: finished,
            nodes: searcher.nodes,
        };
        for (i, line) in lines.iter().enumerate() {
            report(&SearchInfo {
                depth,
                rank: (line_count > 1).then_some(i + 1),
                seldepth: searcher.seldepth,
                score: line.score,
                nodes: searcher.nodes + helper_nodes.load(Ordering::Relaxed),
                elapsed: searcher.start.elapsed(),
                hashfull: tt.hashfull(),
                pv: &line.pv,
            });
        }
        if searcher.aborted {
            break;
        }
        if searcher.soft_limit_reached() {
            break;
        }
    }
    result.nodes = searcher.nodes;
    result
}

struct Searcher<'a> {
    stop: &'a AtomicBool,
    pondering: Option<&'a AtomicBool>,
    contempt: Score,
    /// Where a helper thread counts its nodes.
    shared_nodes: Option<&'a AtomicU64>,
    tt: &'a TranspositionTable,
    node_limit: u64,
    deadlines: Deadlines,
    start: Instant,
    nodes: u64,
    /// Share of the last iteration's nodes spent on its best move.
    best_move_share: f64,
    seldepth: usize,
    aborted: bool,
    /// Hashes of game and search-path positions before the current node.
    hash_stack: Vec<u64>,
    pv: PvTable,
    /// Per ply; fresh for every search.
    killers: [Killers; MAX_PLY],
    history: &'a mut History,
    correction: &'a mut Correction,
    prediction: &'a mut Prediction,
    /// Entry of the move played at each ply for the prediction.
    arrivals: [usize; MAX_PLY],
    /// Move played at each ply of the current path; `Move::NULL` for a
    /// null move.
    played: [Move; MAX_PLY],
    /// Continuation context of the move at each ply; `None` for a null move.
    played_conts: [Continuation; MAX_PLY],
    /// Static evaluation at each ply of the current path; `NO_EVAL` in
    /// check and at the root.
    evals: [Score; MAX_PLY],
    /// Move left out of the search at each ply; `Move::NULL` outside of
    /// singularity tests.
    excluded: [Move; MAX_PLY],
    /// Null moves are allowed from this ply on; raised while one is verified.
    null_move_from: usize,
    /// Depth of the current iteration.
    root_depth: usize,
    /// How many moves the root position has, searched or not.
    legal_root_moves: usize,
    reductions: Reductions,
    evaluator: &'a mut Evaluator,
}

impl Searcher<'_> {
    /// Searches the root with a narrow window around the `previous` score,
    /// which cuts off more, and widens it until the score fits.
    fn aspiration(
        &mut self,
        pos: &Position,
        moves: &mut [Move],
        depth: i32,
        previous: Score,
    ) -> Score {
        let mut delta = params::aspiration_delta();
        let (mut alpha, mut beta) = if depth >= ASPIRATION_MIN_DEPTH {
            (
                (previous - delta).max(-INFINITY),
                (previous + delta).min(INFINITY),
            )
        } else {
            (-INFINITY, INFINITY)
        };
        loop {
            let score = self.root(pos, moves, depth, alpha, beta);
            if self.aborted {
                return score;
            }
            delta *= 2;
            if score <= alpha {
                alpha = (score - delta).max(-INFINITY);
            } else if score >= beta {
                beta = (score + delta).min(INFINITY);
                move_to_front(moves, self.pv.line(0)[0]);
            } else {
                return score;
            }
        }
    }

    /// One root search. The PV is empty if no move beats `alpha`.
    fn root(
        &mut self,
        pos: &Position,
        moves: &[Move],
        depth: i32,
        mut alpha: Score,
        beta: Score,
    ) -> Score {
        self.pv.clear(0);
        self.nodes += 1;
        let first_node = self.nodes;
        let mut best_move_nodes = 0;
        let mut best = -INFINITY;
        self.hash_stack.push(pos.hash());
        for (i, &mv) in moves.iter().enumerate() {
            self.arrivals[0] = arrival(pos, mv);
            self.played_conts[0] = Some(continuation(moved_piece(pos, mv), mv.to()));
            let mut child = *pos;
            child.make_move(mv);
            self.played[0] = mv;
            let nodes_before = self.nodes;
            let late = (i > 0).then_some(0);
            let score = self.search_child(&child, depth - 1, 1, alpha, beta, late, false);
            if self.aborted {
                break;
            }
            best = best.max(score);
            if score > alpha {
                alpha = score;
                self.pv.update(0, mv);
                best_move_nodes = self.nodes - nodes_before;
                if alpha >= beta {
                    break;
                }
            }
        }
        let total = (self.nodes - first_node).max(1);
        self.best_move_share = best_move_nodes as f64 / total as f64;
        self.hash_stack.pop();
        // Without some of its moves the position looks worse than it is.
        if !self.aborted
            && moves.len() == self.legal_root_moves
            && let Some(&best_move) = self.pv.line(0).first()
        {
            let bound = if best >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.tt.store(pos.hash(), best_move, best, depth, bound, 0);
        }
        best
    }

    /// Principal variation search: the first move gets the full window, the
    /// rest a null window that only proves they are no better. A move that
    /// beats alpha anyway is searched again with the full window.
    ///
    /// `late` is `None` for the first move, otherwise the late move
    /// reduction. A reduced move that beats alpha is first verified at full
    /// depth. `cut_node` tells whether the parent is expected to fail high.
    /// Returns the score from the parent's point of view.
    #[allow(clippy::too_many_arguments)]
    fn search_child(
        &mut self,
        child: &Position,
        depth: i32,
        ply: usize,
        alpha: Score,
        beta: Score,
        late: Option<i32>,
        cut_node: bool,
    ) -> Score {
        let Some(reduction) = late else {
            let child_cut = beta - alpha == 1 && !cut_node;
            return -self.negamax(child, depth, ply, -beta, -alpha, child_cut);
        };
        let mut score = -self.negamax(child, depth - reduction, ply, -alpha - 1, -alpha, true);
        if reduction > 0 && score > alpha && !self.aborted {
            score = -self.negamax(child, depth, ply, -alpha - 1, -alpha, !cut_node);
        }
        if score > alpha && score < beta && !self.aborted {
            -self.negamax(child, depth, ply, -beta, -alpha, false)
        } else {
            score
        }
    }

    /// `cut_node`: the null window is expected to fail high.
    fn negamax(
        &mut self,
        pos: &Position,
        mut depth: i32,
        ply: usize,
        mut alpha: Score,
        beta: Score,
        cut_node: bool,
    ) -> Score {
        // Before dropping into quiescence: a repetition reached by the last
        // move of the main search must still be scored as a draw.
        if self.is_repetition(pos) {
            self.pv.clear(ply);
            return self.draw_score(ply);
        }
        // Check extension: forcing lines are resolved instead of being cut
        // at the horizon. Bounded by MAX_PLY and repetition detection.
        let in_check = pos.in_check();
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.quiescence(pos, ply, alpha, beta);
        }
        self.pv.clear(ply);
        if self.should_abort() {
            return 0;
        }
        self.nodes += 1;

        if ply >= MAX_PLY - 1 {
            return self.evaluator.evaluate(pos, ply);
        }

        let mut tt_move = Move::NULL;
        let probcut_beta = beta + PROBCUT_MARGIN;
        let mut probcut_hopeless = false;
        let excluded = self.excluded[ply];
        let tt_entry = self.tt.probe(pos.hash(), ply);
        if let Some(entry) = tt_entry {
            tt_move = entry.mv;
            probcut_hopeless = entry.depth >= depth - PROBCUT_REDUCTION
                && entry.bound != Bound::Lower
                && entry.score < probcut_beta;
            // The entry describes the node with all of its moves.
            let cutoff = excluded.is_null()
                && entry.depth >= depth
                && match entry.bound {
                    Bound::Exact => true,
                    Bound::Lower => entry.score >= beta,
                    Bound::Upper => entry.score <= alpha,
                };
            if cutoff {
                return entry.score;
            }
        }

        // Internal iterative reduction: without a stored move, ordering is
        // poor and the node probably unimportant; a shallower search is
        // cheaper and fills the table for the next iteration.
        if tt_move.is_null() && depth >= IIR_MIN_DEPTH {
            depth -= 1;
        }

        let pv_node = beta - alpha > 1;
        let rfp = !pv_node
            && !in_check
            && excluded.is_null()
            && depth <= RFP_MAX_DEPTH
            && beta.abs() < MATE_BOUND;
        let rfp_beta = beta + params::rfp_margin() * depth;
        if rfp && let Some(eval) = self.surely_reaches(pos, ply, rfp_beta) {
            return eval;
        }
        let static_eval = if in_check {
            NO_EVAL
        } else {
            self.static_eval(pos, ply)
        };
        self.evals[ply] = static_eval;
        // Improving: better than two plies ago, i.e. at our last move.
        let improving = !in_check
            && ply >= 2
            && self.evals[ply - 2] != NO_EVAL
            && static_eval > self.evals[ply - 2];

        // Reverse futility pruning: near the horizon, a position this far
        // above beta is not going to drop below it.
        if rfp && static_eval >= rfp_beta {
            return static_eval;
        }

        // Razoring: this far below alpha only a capture can help, and
        // quiescence search tells whether one does.
        if !pv_node
            && !in_check
            && excluded.is_null()
            && depth <= RAZOR_MAX_DEPTH
            && alpha.abs() < MATE_BOUND
            && static_eval + RAZOR_BASE + RAZOR_MARGIN * depth * depth <= alpha
        {
            let score = self.quiescence(pos, ply, alpha, beta);
            if score <= alpha || self.aborted {
                return score;
            }
        }

        // Null-move pruning: if the opponent cannot punish passing, a real
        // move would almost certainly fail high as well. Unsound in
        // zugzwang, which mostly arises with only pawns left.
        if !pv_node
            && !in_check
            && excluded.is_null()
            && depth >= NULL_MOVE_MIN_DEPTH
            && ply >= self.null_move_from
            && !self.played[ply - 1].is_null()
            && has_non_pawn_material(pos)
            && static_eval >= beta
        {
            let reduction = (params::nmp_base() + params::nmp_depth() * depth) / 100;
            let mut child = *pos;
            child.make_null_move();
            self.played[ply] = Move::NULL;
            self.played_conts[ply] = None;
            self.arrivals[ply] = prediction::NULL;
            self.hash_stack.push(pos.hash());
            let score = -self.negamax(
                &child,
                depth - 1 - reduction,
                ply + 1,
                -beta,
                -beta + 1,
                !cut_node,
            );
            self.hash_stack.pop();
            if self.aborted {
                return 0;
            }
            if score >= beta {
                // A mate found after passing is not proven for real moves.
                let score = if score >= MATE_BOUND { beta } else { score };
                if depth < NULL_MOVE_VERIFY_DEPTH || self.null_move_from > 0 {
                    return score;
                }
                // Passing hides slow threats against the king, so the first
                // plies of this search do without it.
                let depth = depth - 1 - reduction;
                self.null_move_from = ply + (3 * depth / 4) as usize;
                let verified = self.negamax(pos, depth, ply, beta - 1, beta, false);
                self.null_move_from = 0;
                if self.aborted {
                    return 0;
                }
                if verified >= beta {
                    return score;
                }
                self.pv.clear(ply);
            }
        }

        // ProbCut: a capture that beats beta by a wide margin in a shallower
        // search would almost certainly beat beta in the full one.
        if !pv_node
            && !in_check
            && excluded.is_null()
            && depth >= PROBCUT_MIN_DEPTH
            && beta.abs() < MATE_BOUND
            && !probcut_hopeless
        {
            let score = self.probcut(pos, depth, ply, probcut_beta, static_eval, cut_node);
            if self.aborted {
                return 0;
            }
            if let Some(score) = score {
                return score;
            }
        }

        // Singular extension: if a shallower search shows every other move to
        // be clearly worse than the stored best move, the node hangs on that
        // one move, which is worth a deeper look.
        let mut extension = 0;
        if let Some(entry) = tt_entry
            && !in_check
            && depth >= SINGULAR_MIN_DEPTH
            && excluded.is_null()
            && !tt_move.is_null()
            && entry.bound != Bound::Upper
            && entry.depth >= depth - SINGULAR_TT_MARGIN
            && entry.score.abs() < MATE_BOUND
            && ply < 2 * self.root_depth
        {
            let threshold = entry.score - SINGULAR_MARGIN * depth;
            self.excluded[ply] = tt_move;
            let score = self.negamax(
                pos,
                (depth - 1) / 2,
                ply,
                threshold - 1,
                threshold,
                cut_node,
            );
            self.excluded[ply] = Move::NULL;
            if self.aborted {
                return 0;
            }
            self.pv.clear(ply);
            if score < threshold {
                let clear = !pv_node && score < threshold - SINGULAR_DOUBLE_MARGIN;
                extension = 1 + i32::from(clear);
            } else if !pv_node && threshold >= beta {
                // Several moves beat beta: the node will fail high anyway.
                return threshold;
            } else if entry.score >= beta || cut_node {
                // Not the only good move, so it needs no full depth.
                extension = -1;
            }
        }

        // The stored best move often causes a cutoff, so it is searched before
        // the other moves are even generated.
        let mut moves = MoveList::new();
        let first = (tt_move != excluded && is_legal(pos, tt_move)).then_some(tt_move);
        if first.is_none() {
            generate_all(pos, &mut moves);
            if moves.is_empty() {
                return if in_check {
                    mated_in(ply)
                } else {
                    self.draw_score(ply)
                };
            }
        }
        // Checked after mate detection: checkmate on the 100th ply still counts.
        if pos.halfmove_clock() >= 100 {
            return self.draw_score(ply);
        }

        let original_alpha = alpha;
        let mut best = -INFINITY;
        let mut best_move = Move::NULL;
        let mut quiets_tried = MoveList::new();
        let mut noisy_tried = MoveList::new();
        self.hash_stack.push(pos.hash());
        let context = Context {
            conts: [
                self.played_conts[ply - 1],
                if ply >= 2 {
                    self.played_conts[ply - 2]
                } else {
                    None
                },
            ],
            threats: threats(pos),
        };
        let mut keys = Keys::new();
        let mut unsorted = Some((&mut moves, &mut keys));
        let mut picker = None;
        let mut picked = 0;
        let mut upcoming = first;
        let mut quiets_skipped = false;
        loop {
            let next = if upcoming.is_some() {
                upcoming.take()
            } else {
                picker
                    .get_or_insert_with(|| {
                        let (moves, keys) = unsorted.take().expect("the picker is made once");
                        if first.is_some() {
                            generate_all(pos, moves);
                        }
                        let mut picker = MovePicker::new(
                            pos,
                            moves,
                            keys,
                            tt_move,
                            &self.killers[ply],
                            self.history,
                            &context,
                        );
                        if first.is_some() {
                            // It comes first again, but has been searched.
                            picker.next();
                        }
                        picker
                    })
                    .next()
            };
            let Some(mv) = next else { break };
            if mv == excluded || quiets_skipped && is_quiet(mv) {
                continue;
            }
            let i = picked;
            picked += 1;
            // Late move pruning: near the horizon, give up once enough quiet
            // moves have failed. A line that is being mated keeps looking
            // for a defence.
            if !pv_node
                && !in_check
                && depth <= LMP_MAX_DEPTH
                && best > -MATE_BOUND
                && is_quiet(mv)
                && quiets_tried.len() >= lmp_threshold(depth)
            {
                quiets_skipped = true;
                if let Some(picker) = &mut picker {
                    picker.skip_quiets();
                }
                continue;
            }
            // Futility pruning: near the horizon, a quiet move cannot lift a
            // static evaluation this far below alpha.
            if !pv_node
                && !in_check
                && depth <= FP_MAX_DEPTH
                && best > -MATE_BOUND
                && is_quiet(mv)
                && static_eval + params::fp_base() + params::fp_margin() * depth <= alpha
            {
                quiets_skipped = true;
                if let Some(picker) = &mut picker {
                    picker.skip_quiets();
                }
                continue;
            }
            // Near the horizon, moves that lose too much material in the
            // exchange on their target square are not worth a search.
            if !pv_node
                && !in_check
                && depth <= SEE_MAX_DEPTH
                && best > -MATE_BOUND
                && !see_ge(
                    pos,
                    mv,
                    -depth
                        * if is_quiet(mv) {
                            params::see_quiet()
                        } else {
                            params::see_noisy()
                        },
                )
            {
                continue;
            }
            self.tt.prefetch(pos.likely_hash_after(mv));
            // Most late moves are refuted at once, too soon for the entry of
            // the next one to arrive if it were only requested then.
            if i > 0
                && let Some(picker) = &mut picker
            {
                upcoming = picker.next();
                if let Some(next) = upcoming {
                    self.tt.prefetch(pos.likely_hash_after(next));
                }
            }
            self.arrivals[ply] = arrival(pos, mv);
            self.played_conts[ply] = Some(continuation(moved_piece(pos, mv), mv.to()));
            let mut child = *pos;
            child.make_move(mv);
            self.played[ply] = mv;
            // Late move reduction: with good ordering, late quiet moves
            // rarely matter. Checks and evasions are never reduced.
            let reduction = if i >= LMR_MIN_MOVES
                && depth >= LMR_MIN_DEPTH
                && is_quiet(mv)
                && !in_check
                && !child.in_check()
            {
                // Less for moves that did well before, more where a cutoff is
                // expected or the position is getting worse.
                let history = 100 * self.history.get(pos, mv, &context) / params::lmr_history();
                let hundredths = self.reductions.get(depth, i)
                    + i32::from(cut_node) * params::lmr_cut_node()
                    + i32::from(!improving) * params::lmr_not_improving()
                    - i32::from(pv_node) * params::lmr_pv_node()
                    - i32::from(self.killers[ply].contains(&mv)) * params::lmr_killer()
                    - history.clamp(-LMR_HISTORY_MAX, LMR_HISTORY_MAX);
                // Leave at least one ply, so it never drops into quiescence.
                (hundredths / 100).clamp(0, depth - 2)
            } else {
                0
            };
            let late = (i > 0).then_some(reduction);
            let new_depth = depth - 1 + if mv == tt_move { extension } else { 0 };
            let score = self.search_child(&child, new_depth, ply + 1, alpha, beta, late, cut_node);
            if self.aborted {
                break;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = mv;
                    self.pv.update(ply, mv);
                    if alpha >= beta {
                        if is_quiet(mv) {
                            push_killer(&mut self.killers[ply], mv);
                            self.history.update(pos, &context, mv, &quiets_tried, depth);
                        }
                        self.history.update_noisy(pos, mv, &noisy_tried, depth);
                        break;
                    }
                }
            }
            if is_quiet(mv) {
                quiets_tried.push(mv);
            } else {
                noisy_tried.push(mv);
            }
        }
        self.hash_stack.pop();
        if !self.aborted && excluded.is_null() {
            let bound = if best >= beta {
                Bound::Lower
            } else if best > original_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            self.tt
                .store(pos.hash(), best_move, best, depth, bound, ply);

            // Learn from quiet results that contradict the evaluation. A
            // bound only does so on its own side.
            let contradicts = match bound {
                Bound::Exact => true,
                Bound::Lower => best > static_eval,
                Bound::Upper => best < static_eval,
            };
            if !pv_node
                && !in_check
                && contradicts
                && best.abs() < MATE_BOUND
                && (best_move.is_null() || is_quiet(best_move))
            {
                self.correction
                    .update(pos, self.last_moves(ply), best - static_eval, depth);
            }
        }
        best
    }

    /// Score of the first capture or promotion that reaches `beta` in a
    /// search `PROBCUT_REDUCTION` plies shallower than `depth`.
    fn probcut(
        &mut self,
        pos: &Position,
        depth: i32,
        ply: usize,
        beta: Score,
        static_eval: Score,
        cut_node: bool,
    ) -> Option<Score> {
        let mut moves = MoveList::new();
        generate_noisy(pos, &mut moves);
        let mut keys = Keys::new();
        let picker = MovePicker::new(
            pos,
            &mut moves,
            &mut keys,
            Move::NULL,
            &NO_KILLERS,
            self.history,
            &Context::NONE,
        )
        .skip_losing_captures(true);
        let depth = depth - PROBCUT_REDUCTION;
        let mut found = None;
        self.hash_stack.push(pos.hash());
        for mv in picker {
            if !see_ge(pos, mv, beta - static_eval) {
                continue;
            }
            self.played[ply] = mv;
            self.arrivals[ply] = arrival(pos, mv);
            self.played_conts[ply] = Some(continuation(moved_piece(pos, mv), mv.to()));
            let mut child = *pos;
            child.make_move(mv);
            // Quiescence search refutes most candidates cheaply.
            let mut score = -self.quiescence(&child, ply + 1, -beta, -beta + 1);
            if score >= beta && !self.aborted {
                score = -self.negamax(&child, depth, ply + 1, -beta, -beta + 1, !cut_node);
            }
            if self.aborted {
                break;
            }
            if score >= beta {
                self.tt
                    .store(pos.hash(), mv, score, depth + 1, Bound::Lower, ply);
                found = Some(score);
                break;
            }
        }
        self.hash_stack.pop();
        found
    }

    /// A draw from the view of the side to move at `ply`.
    fn draw_score(&self, ply: usize) -> Score {
        if ply.is_multiple_of(2) {
            DRAW - self.contempt
        } else {
            DRAW + self.contempt
        }
    }

    /// Network evaluation, corrected by what the search has learned.
    fn static_eval(&mut self, pos: &Position, ply: usize) -> Score {
        // The network takes long enough for the corrections to arrive.
        let places = self.correction.locate(pos, self.last_moves(ply));
        let eval = scaled(pos, self.evaluator.evaluate(pos, ply));
        let eval = self.correction.apply(&places, eval);
        if ply > 0 && self.evals[ply - 1] != NO_EVAL {
            let arrival = self.arrivals[ply - 1];
            self.prediction.learn(arrival, self.evals[ply - 1], eval);
        }
        eval
    }

    /// A cautious prediction of the static evaluation, if it is at least
    /// `bound`. Saves the network where it could not change the decision.
    #[inline(always)]
    fn surely_reaches(&self, pos: &Position, ply: usize, bound: Score) -> Option<Score> {
        let parent = self.evals[ply.checked_sub(1)?];
        // Few pieces can turn any advantage into a draw.
        if parent == NO_EVAL || pos.occupied().count() < PREDICTION_MIN_PIECES {
            return None;
        }
        let eval = (self.prediction).at_least(self.arrivals[ply - 1], parent, PREDICTION_CAUTION);
        (eval >= bound && eval < MATE_BOUND).then_some(eval)
    }

    /// Index of the two moves before `ply`, if both are known.
    fn last_moves(&self, ply: usize) -> Option<usize> {
        let last = self.played_conts[ply.checked_sub(1)?]?;
        let before = self.played_conts[ply.checked_sub(2)?]?;
        // A continuation is the offset of a table by (piece, destination).
        Some(before + last / PIECE_SQUARES)
    }

    /// Resolves captures until the position is quiet, so the static
    /// evaluation is never taken in the middle of an exchange.
    fn quiescence(&mut self, pos: &Position, ply: usize, mut alpha: Score, beta: Score) -> Score {
        self.pv.clear(ply);
        if self.should_abort() {
            return 0;
        }
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        if ply >= MAX_PLY - 1 {
            return self.evaluator.evaluate(pos, ply);
        }

        // Every stored result was searched at least as deep as this one.
        let mut tt_move = Move::NULL;
        let mut keep_entry = false;
        if let Some(entry) = self.tt.probe(pos.hash(), ply) {
            tt_move = entry.mv;
            let cutoff = match entry.bound {
                Bound::Exact => true,
                Bound::Lower => entry.score >= beta,
                Bound::Upper => entry.score <= alpha,
            };
            // On the principal variation a cutoff would shorten the line.
            if cutoff && beta - alpha == 1 {
                return entry.score;
            }
            keep_entry = entry.depth > 0;
        }

        let original_alpha = alpha;
        let in_check = pos.in_check();
        let mut moves = MoveList::new();
        let mut best;
        if in_check {
            // No stand-pat in check: every evasion must be considered.
            generate_all(pos, &mut moves);
            if moves.is_empty() {
                return mated_in(ply);
            }
            best = -INFINITY;
            self.evals[ply] = NO_EVAL;
        } else {
            best = match self.surely_reaches(pos, ply, beta) {
                Some(eval) => eval,
                None => self.static_eval(pos, ply),
            };
            self.evals[ply] = best;
            if best >= beta {
                if !keep_entry {
                    self.tt
                        .store(pos.hash(), Move::NULL, best, 0, Bound::Lower, ply);
                }
                return best;
            }
            alpha = alpha.max(best);
            generate_noisy(pos, &mut moves);
        }

        // Losing captures cannot beat standing pat; evasions are all searched.
        let mut keys = Keys::new();
        let mut picker = MovePicker::new(
            pos,
            &mut moves,
            &mut keys,
            tt_move,
            &NO_KILLERS,
            self.history,
            &Context::NONE,
        )
        .skip_losing_captures(!in_check);
        let mut best_move = Move::NULL;
        let mut upcoming = picker.next();
        while let Some(mv) = upcoming {
            self.tt.prefetch(pos.likely_hash_after(mv));
            upcoming = picker.next();
            if let Some(next) = upcoming {
                self.tt.prefetch(pos.likely_hash_after(next));
            }
            self.arrivals[ply] = arrival(pos, mv);
            self.played_conts[ply] = Some(continuation(moved_piece(pos, mv), mv.to()));
            let mut child = *pos;
            child.make_move(mv);
            let score = -self.quiescence(&child, ply + 1, -beta, -alpha);
            if self.aborted {
                break;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = mv;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        if !self.aborted && !keep_entry {
            let bound = if best >= beta {
                Bound::Lower
            } else if best > original_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            self.tt.store(pos.hash(), best_move, best, 0, bound, ply);
        }
        best
    }

    /// Any earlier occurrence since the last irreversible move counts as a
    /// draw (two-fold inside the search tree is sufficient and faster).
    fn is_repetition(&self, pos: &Position) -> bool {
        let window = usize::from(pos.halfmove_clock()).min(self.hash_stack.len());
        self.hash_stack[self.hash_stack.len() - window..]
            .iter()
            .rev()
            .skip(1)
            .step_by(2)
            .any(|&h| h == pos.hash())
    }

    #[inline(always)]
    fn should_abort(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes >= self.node_limit {
            self.aborted = true;
        } else if self.nodes.is_multiple_of(POLL_INTERVAL) {
            if let Some(shared) = self.shared_nodes {
                shared.fetch_add(POLL_INTERVAL, Ordering::Relaxed);
            }
            let hard_expired = self
                .deadlines
                .hard
                .is_some_and(|t| self.start.elapsed() >= t && !self.is_pondering());
            self.aborted = hard_expired || self.stop.load(Ordering::Relaxed);
        }
        self.aborted
    }

    fn is_pondering(&self) -> bool {
        self.pondering.is_some_and(|p| p.load(Ordering::Relaxed))
    }

    /// Whether another iteration should not be started. A best move that took
    /// most of the effort has no serious rival, which saves time for
    /// positions where the choice is hard.
    fn soft_limit_reached(&self) -> bool {
        let expired = || {
            let soft = self.deadlines.soft?;
            let hard = self.deadlines.hard?;
            // Equal limits mean a fixed time per move.
            let scaled = if soft < hard {
                soft.mul_f64((1.5 - self.best_move_share) * 1.8).min(hard)
            } else {
                soft
            };
            Some(self.start.elapsed() >= scaled && !self.is_pondering())
        };
        self.stop.load(Ordering::Relaxed)
            || self.nodes >= self.node_limit
            || expired().unwrap_or(false)
    }
}

/// Triangular principal-variation table.
struct PvTable {
    moves: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    len: [usize; MAX_PLY],
}

impl PvTable {
    fn new() -> PvTable {
        PvTable {
            moves: Box::new([[Move::NULL; MAX_PLY]; MAX_PLY]),
            len: [0; MAX_PLY],
        }
    }

    #[inline(always)]
    fn clear(&mut self, ply: usize) {
        self.len[ply] = 0;
    }

    /// Sets the line at `ply` to `mv` followed by the line at `ply + 1`.
    #[inline(always)]
    fn update(&mut self, ply: usize, mv: Move) {
        let child_len = if ply + 1 < MAX_PLY {
            self.len[ply + 1]
        } else {
            0
        };
        let (head, tail) = self.moves.split_at_mut(ply + 1);
        let line = &mut head[ply];
        line[0] = mv;
        if child_len > 0 {
            line[1..=child_len].copy_from_slice(&tail[0][..child_len]);
        }
        self.len[ply] = child_len + 1;
    }

    fn line(&self, ply: usize) -> &[Move] {
        &self.moves[ply][..self.len[ply]]
    }
}
