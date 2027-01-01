//! UCI protocol front end.
//!
//! The search runs on its own thread so that `stop`, `isready` and `quit`
//! are answered at any time. Invalid input never terminates the engine:
//! errors are reported as `info string` lines and the previous state is kept.

use std::fmt::{self, Write as _};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chess_core::Position;
use chess_core::perft::divide;
use search::tt::{DEFAULT_HASH_MB, MAX_HASH_MB};
use search::{Memory, SearchInfo, SearchLimits, TranspositionTable, score};

const NAME: &str = concat!("Makalu ", env!("CARGO_PKG_VERSION"));
const AUTHOR: &str = "Robin";
const DEFAULT_MOVE_OVERHEAD_MS: u64 = 10;
const MAX_MOVE_OVERHEAD_MS: u64 = 5_000;
const MAX_CONTEMPT: i32 = 100;
const MAX_THREADS: usize = 512;
/// No position has more legal moves.
const MAX_MULTI_PV: usize = 218;

struct SearchThread {
    stop: Arc<AtomicBool>,
    /// Set while the opponent has not played the expected move yet.
    pondering: Option<Arc<AtomicBool>>,
    handle: JoinHandle<()>,
}

pub struct Uci<W: Write + Send + 'static> {
    position: Position,
    /// Hashes of all game positions before `position`, for repetition detection.
    history: Vec<u64>,
    chess960: bool,
    move_overhead: Duration,
    contempt: i32,
    multi_pv: usize,
    tt: Arc<TranspositionTable>,
    /// Only ever locked by the one search running at a time.
    /// One per search thread.
    memories: Arc<Mutex<Vec<Memory>>>,
    threads: usize,
    out: Arc<Mutex<W>>,
    search: Option<SearchThread>,
}

/// Writes one line and flushes. Output from the UCI and search threads is
/// serialised through the mutex, so lines never interleave.
fn send<W: Write>(out: &Mutex<W>, line: fmt::Arguments) -> io::Result<()> {
    let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
    out.write_fmt(line)?;
    out.write_all(b"\n")?;
    out.flush()
}

enum Go {
    Perft(u32),
    Search(SearchLimits),
}

impl<W: Write + Send + 'static> Uci<W> {
    pub fn new(out: W) -> Uci<W> {
        Uci {
            position: Position::startpos(),
            history: Vec::new(),
            chess960: false,
            move_overhead: Duration::from_millis(DEFAULT_MOVE_OVERHEAD_MS),
            contempt: 0,
            multi_pv: 1,
            tt: Arc::new(TranspositionTable::new(DEFAULT_HASH_MB)),
            memories: Arc::default(),
            threads: 1,
            out: Arc::new(Mutex::new(out)),
            search: None,
        }
    }

    /// Processes commands until `quit` or end of input.
    pub fn run(&mut self, input: impl BufRead) -> io::Result<()> {
        for line in input.lines() {
            if !self.handle(line?.trim())? {
                break;
            }
        }
        self.stop_search();
        Ok(())
    }

    /// Handles one command line. Returns `false` on `quit`. Only output
    /// failures are returned as errors; bad commands are reported to the GUI.
    pub fn handle(&mut self, line: &str) -> io::Result<bool> {
        let (command, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let args = args.trim();
        let error = match command {
            "" => None,
            "uci" => {
                self.identify()?;
                None
            }
            "isready" => {
                self.send(format_args!("readyok"))?;
                None
            }
            "ucinewgame" => {
                self.stop_search();
                self.position = Position::startpos();
                self.tt.clear();
                self.memories = Arc::default();
                self.history.clear();
                None
            }
            "setoption" => {
                self.stop_search();
                self.set_option(args).err()
            }
            "position" => {
                self.stop_search();
                self.set_position(args).err()
            }
            "go" => {
                self.stop_search();
                match self.parse_go(args) {
                    Ok(Go::Perft(depth)) => self.perft(depth).map(|()| None)?,
                    Ok(Go::Search(limits)) => self.start_search(limits).map(|()| None)?,
                    Err(e) => Some(e),
                }
            }
            "stop" => {
                self.stop_search();
                None
            }
            "ponderhit" => self.ponder_hit().err(),
            "d" => {
                self.send(format_args!("{}", self.position))?;
                None
            }
            "eval" => {
                let eval = search::nnue::Evaluator::new().evaluate(&self.position, 0);
                self.send(format_args!(
                    "info string static eval {eval} cp (side to move)"
                ))?;
                None
            }
            "quit" => {
                self.stop_search();
                return Ok(false);
            }
            _ => Some(format!("unknown command '{command}'")),
        };
        if let Some(message) = error {
            self.send(format_args!("info string error: {message}"))?;
        }
        Ok(true)
    }

    fn send(&self, line: fmt::Arguments) -> io::Result<()> {
        send(&self.out, line)
    }

    fn identify(&self) -> io::Result<()> {
        self.send(format_args!("id name {NAME}"))?;
        self.send(format_args!("id author {AUTHOR}"))?;
        self.send(format_args!(
            "option name Hash type spin default {DEFAULT_HASH_MB} min 1 max {MAX_HASH_MB}"
        ))?;
        self.send(format_args!(
            "option name Threads type spin default 1 min 1 max {MAX_THREADS}"
        ))?;
        self.send(format_args!(
            "option name MultiPV type spin default 1 min 1 max {MAX_MULTI_PV}"
        ))?;
        self.send(format_args!("option name Ponder type check default false"))?;
        self.send(format_args!(
            "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min 0 max {MAX_MOVE_OVERHEAD_MS}"
        ))?;
        self.send(format_args!(
            "option name Contempt type spin default 0 min -{MAX_CONTEMPT} max {MAX_CONTEMPT}"
        ))?;
        self.send(format_args!(
            "option name UCI_Chess960 type check default false"
        ))?;
        #[cfg(feature = "tune")]
        for p in search::params::ALL {
            self.send(format_args!(
                "option name {} type spin default {} min {} max {}",
                p.name, p.default, p.min, p.max
            ))?;
        }
        self.send(format_args!("uciok"))
    }

    fn set_option(&mut self, args: &str) -> Result<(), String> {
        let rest = args
            .strip_prefix("name ")
            .ok_or("expected 'setoption name <id> [value <x>]'")?;
        let (name, value) = match rest.split_once(" value ") {
            Some((name, value)) => (name.trim(), value.trim()),
            None => (rest.trim(), ""),
        };
        if name.eq_ignore_ascii_case("UCI_Chess960") {
            self.chess960 = match value {
                "true" => true,
                "false" => false,
                _ => return Err(format!("invalid value '{value}' for UCI_Chess960")),
            };
        } else if name.eq_ignore_ascii_case("Ponder") {
            // Only tells that the GUI may send `go ponder`.
            if !matches!(value, "true" | "false") {
                return Err(format!("invalid value '{value}' for Ponder"));
            }
        } else if name.eq_ignore_ascii_case("Hash") {
            let mb = value
                .parse::<usize>()
                .ok()
                .filter(|mb| (1..=MAX_HASH_MB).contains(mb))
                .ok_or_else(|| format!("invalid value '{value}' for Hash"))?;
            // The search thread has been joined, so this is the only reference.
            self.tt = Arc::new(TranspositionTable::new(mb));
        } else if name.eq_ignore_ascii_case("Threads") {
            self.threads = value
                .parse()
                .ok()
                .filter(|threads| (1..=MAX_THREADS).contains(threads))
                .ok_or_else(|| format!("invalid value '{value}' for Threads"))?;
        } else if name.eq_ignore_ascii_case("MultiPV") {
            self.multi_pv = value
                .parse()
                .ok()
                .filter(|lines| (1..=MAX_MULTI_PV).contains(lines))
                .ok_or_else(|| format!("invalid value '{value}' for MultiPV"))?;
        } else if name.eq_ignore_ascii_case("Move Overhead") {
            let ms = value
                .parse::<u64>()
                .ok()
                .filter(|ms| *ms <= MAX_MOVE_OVERHEAD_MS)
                .ok_or_else(|| format!("invalid value '{value}' for Move Overhead"))?;
            self.move_overhead = Duration::from_millis(ms);
        } else if name.eq_ignore_ascii_case("Contempt") {
            self.contempt = value
                .parse()
                .ok()
                .filter(|cp: &i32| (-MAX_CONTEMPT..=MAX_CONTEMPT).contains(cp))
                .ok_or_else(|| format!("invalid value '{value}' for Contempt"))?;
        } else if !set_parameter(name, value)? {
            return Err(format!("unknown option '{name}'"));
        }
        Ok(())
    }

    /// `position (startpos | fen <fen>) [moves <m1> ...]`. The new position
    /// is committed only if the whole command parses.
    fn set_position(&mut self, args: &str) -> Result<(), String> {
        let (setup, moves) = match args.split_once("moves") {
            Some((setup, moves)) => (setup.trim(), moves),
            None => (args, ""),
        };
        let mut position = if setup == "startpos" {
            Position::startpos()
        } else if let Some(fen) = setup.strip_prefix("fen") {
            Position::from_fen(fen.trim()).map_err(|e| e.to_string())?
        } else {
            return Err("expected 'startpos' or 'fen <fen>'".into());
        };
        let mut history = Vec::new();
        for text in moves.split_whitespace() {
            let mv = position
                .parse_uci_move(text, self.chess960)
                .ok_or_else(|| format!("illegal move '{text}'"))?;
            history.push(position.hash());
            position.make_move(mv);
        }
        self.position = position;
        self.history = history;
        Ok(())
    }

    fn parse_go(&self, args: &str) -> Result<Go, String> {
        fn value<T: std::str::FromStr>(name: &str, token: Option<&str>) -> Result<T, String> {
            token
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| format!("missing or invalid value for '{name}'"))
        }
        // Some GUIs send negative clock times when flagging; treat them as 0.
        fn millis(name: &str, token: Option<&str>) -> Result<Duration, String> {
            value::<i64>(name, token).map(|ms| Duration::from_millis(ms.max(0) as u64))
        }

        let mut limits = SearchLimits {
            move_overhead: self.move_overhead,
            contempt: self.contempt,
            multi_pv: self.multi_pv,
            ..Default::default()
        };
        let mut tokens = args.split_whitespace().peekable();
        while let Some(token) = tokens.next() {
            match token {
                "infinite" => limits.infinite = true,
                "ponder" => limits.pondering = Some(Arc::new(AtomicBool::new(true))),
                "perft" => return value(token, tokens.next()).map(Go::Perft),
                "wtime" => limits.time[0] = Some(millis(token, tokens.next())?),
                "btime" => limits.time[1] = Some(millis(token, tokens.next())?),
                "winc" => limits.increment[0] = millis(token, tokens.next())?,
                "binc" => limits.increment[1] = millis(token, tokens.next())?,
                "movetime" => limits.movetime = Some(millis(token, tokens.next())?),
                "movestogo" => limits.moves_to_go = Some(value(token, tokens.next())?),
                "depth" => limits.depth = Some(value(token, tokens.next())?),
                "nodes" => limits.nodes = Some(value(token, tokens.next())?),
                "searchmoves" => {
                    let mut next = || {
                        let mv = self
                            .position
                            .parse_uci_move(tokens.peek()?, self.chess960)?;
                        tokens.next();
                        Some(mv)
                    };
                    let moves = &mut limits.search_moves;
                    moves.extend(std::iter::from_fn(&mut next));
                    if moves.is_empty() {
                        return Err("expected legal moves after 'searchmoves'".into());
                    }
                }
                _ => return Err(format!("unsupported go parameter '{token}'")),
            }
        }
        Ok(Go::Search(limits))
    }

    fn start_search(&mut self, limits: SearchLimits) -> io::Result<()> {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let pondering = limits.pondering.clone();
        let out = Arc::clone(&self.out);
        let position = self.position;
        let history = self.history.clone();
        let chess960 = self.chess960;
        let tt = Arc::clone(&self.tt);
        let memories = Arc::clone(&self.memories);
        let threads = self.threads;

        let handle = thread::Builder::new()
            .name("search".into())
            .stack_size(search::STACK_SIZE)
            .spawn(move || {
                let mut memories = memories.lock().unwrap_or_else(PoisonError::into_inner);
                memories.resize_with(threads, Memory::new);
                let (memory, helpers) = memories
                    .split_first_mut()
                    .expect("there is at least one thread");
                let mut last_info = String::new();
                let result = search::search(
                    &position,
                    &history,
                    &limits,
                    &thread_stop,
                    &tt,
                    memory,
                    helpers,
                    |info| {
                        let line = InfoLine { info, chess960 }.to_string();
                        let _ = send(&out, format_args!("{line}"));
                        if info.rank.is_none_or(|rank| rank == 1) {
                            last_info.clear();
                        } else {
                            last_info.push('\n');
                        }
                        last_info.push_str(&line);
                    },
                );
                // UCI: in infinite mode, `bestmove` may only be sent after
                // `stop`, and while pondering only after that or `ponderhit`.
                let must_wait = || {
                    let pondering = limits.pondering.as_ref();
                    limits.infinite || pondering.is_some_and(|p| p.load(Ordering::Acquire))
                };
                while must_wait() && !thread_stop.load(Ordering::Acquire) {
                    thread::park();
                }
                // GUIs drop what they received before `ponderhit`.
                if limits.pondering.is_some() && !last_info.is_empty() {
                    let _ = send(&out, format_args!("{last_info}"));
                }
                let best_move = result.best_move.uci(chess960);
                let _ = match result.reply {
                    Some(reply) => send(
                        &out,
                        format_args!("bestmove {best_move} ponder {}", reply.uci(chess960)),
                    ),
                    None => send(&out, format_args!("bestmove {best_move}")),
                };
            })?;
        self.search = Some(SearchThread {
            stop,
            pondering,
            handle,
        });
        Ok(())
    }

    /// The opponent played the expected move: the running search goes on
    /// under its time limits.
    fn ponder_hit(&self) -> Result<(), String> {
        let search = self.search.as_ref();
        let (search, pondering) = search
            .and_then(|s| Some((s, s.pondering.as_ref()?)))
            .ok_or("ponderhit without 'go ponder'")?;
        pondering.store(false, Ordering::Release);
        search.handle.thread().unpark();
        Ok(())
    }

    /// Signals the running search (if any) to stop and waits for its
    /// `bestmove`. Safe to call when no search is running.
    fn stop_search(&mut self) {
        if let Some(search) = self.search.take() {
            search.stop.store(true, Ordering::Release);
            search.handle.thread().unpark();
            if search.handle.join().is_err() {
                let _ = self.send(format_args!("info string error: search thread panicked"));
            }
        }
    }

    /// Waits for a finite search to finish on its own.
    #[cfg(test)]
    fn wait_for_search(&mut self) {
        if let Some(search) = self.search.take() {
            search.handle.join().expect("search thread panicked");
        }
    }

    /// Divide output in the format used by common perft debugging tools.
    fn perft(&self, depth: u32) -> io::Result<()> {
        let start = Instant::now();
        let split = divide(&self.position, depth);
        let total: u64 = split.iter().map(|&(_, n)| n).sum();
        let elapsed = start.elapsed();
        for (mv, nodes) in &split {
            self.send(format_args!("{}: {nodes}", mv.uci(self.chess960)))?;
        }
        self.send(format_args!("\nNodes searched: {total}"))?;
        self.send(format_args!(
            "info string time {} ms, {:.0} knps",
            elapsed.as_millis(),
            total as f64 / elapsed.as_secs_f64().max(1e-9) / 1e3
        ))
    }
}

/// `info depth … score … pv …` line for one completed iteration.
struct InfoLine<'a, 'b> {
    info: &'a SearchInfo<'b>,
    chess960: bool,
}

impl fmt::Display for InfoLine<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let info = self.info;
        let ms = info.elapsed.as_millis();
        let nps = (info.nodes as u128 * 1000) / ms.max(1);
        write!(f, "info depth {} seldepth {}", info.depth, info.seldepth)?;
        if let Some(rank) = info.rank {
            write!(f, " multipv {rank}")?;
        }
        write!(
            f,
            " score {} nodes {} nps {nps} hashfull {} time {ms} pv",
            score::uci(info.score),
            info.nodes,
            info.hashfull,
        )?;
        for mv in info.pv {
            f.write_char(' ')?;
            write!(f, "{}", mv.uci(self.chess960))?;
        }
        Ok(())
    }
}

/// Sets a search parameter; `false` if there is none of that name.
#[cfg(feature = "tune")]
fn set_parameter(name: &str, value: &str) -> Result<bool, String> {
    let Some(param) = search::params::ALL.iter().find(|p| p.name == name) else {
        return Ok(false);
    };
    let value = value
        .parse()
        .map_err(|_| format!("invalid value '{value}' for {name}"))?;
    param.set(value);
    Ok(true)
}

#[cfg(not(feature = "tune"))]
fn set_parameter(_: &str, _: &str) -> Result<bool, String> {
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Thread-safe output buffer shared between the test and the engine.
    #[derive(Clone, Default)]
    struct Buffer(Arc<Mutex<Vec<u8>>>);

    impl Write for Buffer {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Buffer {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    fn engine() -> (Uci<Buffer>, Buffer) {
        let buffer = Buffer::default();
        (Uci::new(buffer.clone()), buffer)
    }

    fn run(commands: &[&str]) -> (Uci<Buffer>, String) {
        let (mut uci, buffer) = engine();
        for c in commands {
            uci.handle(c).unwrap();
        }
        uci.wait_for_search();
        (uci, buffer.text())
    }

    #[test]
    fn handshake() {
        let (_, out) = run(&["uci", "isready"]);
        assert!(out.contains("uciok") && out.contains("readyok"));
    }

    #[test]
    fn position_with_moves_records_history() {
        let (uci, out) = run(&["position startpos moves e2e4 e7e5 g1f3"]);
        assert!(out.is_empty(), "{out}");
        assert_eq!(
            uci.position.to_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
        );
        assert_eq!(uci.history.len(), 3);
        assert_eq!(uci.history[0], Position::startpos().hash());
    }

    #[test]
    fn invalid_input_keeps_state() {
        let (uci, out) = run(&[
            "position startpos moves e2e4",
            "position startpos moves e2e4 e2e4",
            "position fen nonsense",
            "go wtime",
            "setoption name Move Overhead value -1",
            "frobnicate",
        ]);
        assert_eq!(out.matches("info string error").count(), 5, "{out}");
        assert_eq!(uci.history.len(), 1);
        assert_eq!(
            uci.move_overhead,
            Duration::from_millis(DEFAULT_MOVE_OVERHEAD_MS)
        );
    }

    #[test]
    fn go_depth_reports_info_and_bestmove() {
        let (_, out) = run(&[
            "position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
            "go depth 3",
        ]);
        assert!(out.contains("info depth 3 "), "{out}");
        assert!(out.contains("score mate 1"), "{out}");
        assert!(out.trim_end().ends_with("bestmove a1a8"), "{out}");
    }

    #[test]
    fn no_legal_moves_gives_null_move() {
        let (_, out) = run(&["position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "go depth 2"]);
        assert!(out.contains("bestmove 0000"), "{out}");
    }

    #[test]
    fn infinite_search_waits_for_stop_and_isready_stays_responsive() {
        let (mut uci, buffer) = engine();
        uci.handle("go infinite").unwrap();
        uci.handle("isready").unwrap();
        thread::sleep(Duration::from_millis(50));
        assert!(buffer.text().contains("readyok"));
        assert!(!buffer.text().contains("bestmove"));
        uci.handle("stop").unwrap();
        assert_eq!(buffer.text().matches("bestmove").count(), 1);
    }

    #[test]
    fn pondering_ignores_the_clock_until_ponderhit() {
        let (mut uci, buffer) = engine();
        uci.handle("go ponder wtime 100 btime 100").unwrap();
        thread::sleep(Duration::from_millis(200));
        assert!(!buffer.text().contains("bestmove"));
        let start = Instant::now();
        uci.handle("ponderhit").unwrap();
        uci.wait_for_search();
        // Its time was already used up.
        assert!(start.elapsed() < Duration::from_millis(100));
        let out = buffer.text();
        let lines: Vec<_> = out.lines().rev().collect();
        assert!(lines[0].starts_with("bestmove "), "{out}");
        assert!(lines[0].contains(" ponder "), "{out}");
        assert!(lines[1].starts_with("info depth "), "{out}");
    }

    #[test]
    fn finished_ponder_search_waits_for_ponderhit_or_stop() {
        for end in ["ponderhit", "stop"] {
            let (mut uci, buffer) = engine();
            uci.handle("go ponder depth 2").unwrap();
            thread::sleep(Duration::from_millis(50));
            assert!(!buffer.text().contains("bestmove"));
            uci.handle(end).unwrap();
            uci.wait_for_search();
            assert_eq!(buffer.text().matches("bestmove").count(), 1);
        }
        let (_, out) = run(&["ponderhit", "go depth 1", "ponderhit"]);
        assert_eq!(out.matches("error").count(), 2, "{out}");
    }

    #[test]
    fn go_parses_clock_parameters() {
        let (uci, _) = engine();
        let Ok(Go::Search(l)) =
            uci.parse_go("wtime 1000 btime -5 winc 10 binc 20 movestogo 5 infinite depth 7")
        else {
            panic!("parse failed");
        };
        assert_eq!(
            l.time,
            [Some(Duration::from_millis(1000)), Some(Duration::ZERO)]
        );
        assert_eq!(
            l.increment,
            [Duration::from_millis(10), Duration::from_millis(20)]
        );
        assert_eq!(
            (l.moves_to_go, l.depth, l.infinite),
            (Some(5), Some(7), true)
        );
    }

    #[test]
    fn searchmoves_takes_moves_up_to_the_next_parameter() {
        let (uci, _) = engine();
        for args in [
            "searchmoves e2e4 d2d4 depth 3",
            "depth 3 searchmoves e2e4 d2d4",
        ] {
            let Ok(Go::Search(limits)) = uci.parse_go(args) else {
                panic!("parse failed");
            };
            let moves: Vec<_> = (limits.search_moves.iter())
                .map(|mv| mv.uci(false).to_string())
                .collect();
            assert_eq!(
                (moves.join(" ").as_str(), limits.depth),
                ("e2e4 d2d4", Some(3))
            );
        }
        assert!(uci.parse_go("searchmoves").is_err());
        assert!(uci.parse_go("searchmoves e2e5").is_err());
    }

    #[test]
    fn multipv_reports_ranked_lines() {
        let (_, out) = run(&["setoption name MultiPV value 2", "go depth 3"]);
        let last: Vec<_> = out
            .lines()
            .filter(|l| l.contains("info depth 3 "))
            .collect();
        assert_eq!(last.len(), 2, "{out}");
        assert!(last[0].contains(" multipv 1 score "), "{out}");
        assert!(last[1].contains(" multipv 2 score "), "{out}");
        let (_, out) = run(&["go depth 3"]);
        assert!(!out.contains("multipv"), "{out}");
    }

    #[test]
    fn several_threads_search_and_stop() {
        let (mut uci, buffer) = engine();
        uci.handle("setoption name Threads value 4").unwrap();
        uci.handle("go infinite").unwrap();
        thread::sleep(Duration::from_millis(50));
        uci.handle("stop").unwrap();
        uci.handle("setoption name Threads value 2").unwrap();
        uci.handle("go depth 5").unwrap();
        uci.wait_for_search();
        let out = buffer.text();
        assert_eq!(out.matches("bestmove").count(), 2, "{out}");
        assert!(!out.contains("error"), "{out}");
    }

    #[test]
    fn chess960_option_changes_castling_notation() {
        let fen = "position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        let (_, standard) = run(&[fen, "go perft 1"]);
        assert!(standard.contains("e1g1: 1"));
        let (_, chess960) = run(&["setoption name UCI_Chess960 value true", fen, "go perft 1"]);
        assert!(chess960.contains("e1h1: 1"));
    }

    #[test]
    fn perft_output() {
        let (_, out) = run(&["position startpos", "go perft 3"]);
        assert!(out.contains("Nodes searched: 8902"));
    }
}
