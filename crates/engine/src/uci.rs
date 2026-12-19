//! UCI protocol front end.
//!
//! Invalid input never terminates the engine: errors are reported as
//! `info string` lines and the previous state is kept.

use std::io::{self, BufRead, Write};
use std::time::Instant;

use chess_core::Position;
use chess_core::movegen::legal_moves;
use chess_core::perft::divide;

const NAME: &str = concat!("Engine ", env!("CARGO_PKG_VERSION"));

pub struct Uci {
    position: Position,
    chess960: bool,
}

impl Default for Uci {
    fn default() -> Uci {
        Uci {
            position: Position::startpos(),
            chess960: false,
        }
    }
}

impl Uci {
    /// Reads commands from stdin until `quit` or end of input.
    pub fn run(&mut self) -> io::Result<()> {
        let stdin = io::stdin();
        let mut out = io::stdout().lock();
        for line in stdin.lock().lines() {
            if !self.handle(line?.trim(), &mut out)? {
                break;
            }
            out.flush()?;
        }
        Ok(())
    }

    /// Handles one command line. Returns `false` on `quit`.
    pub fn handle(&mut self, line: &str, out: &mut impl Write) -> io::Result<bool> {
        let (command, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let args = args.trim();
        let result = match command {
            "" => Ok(()),
            "uci" => {
                writeln!(out, "id name {NAME}")?;
                writeln!(out, "id author the Engine developers")?;
                writeln!(out, "option name UCI_Chess960 type check default false")?;
                writeln!(out, "uciok")?;
                Ok(())
            }
            "isready" => {
                writeln!(out, "readyok")?;
                Ok(())
            }
            "ucinewgame" => {
                self.position = Position::startpos();
                Ok(())
            }
            "setoption" => self.set_option(args),
            "position" => self.set_position(args),
            "go" => self.go(args, out),
            "d" => {
                writeln!(out, "{}", self.position)?;
                Ok(())
            }
            "quit" => return Ok(false),
            _ => Err(format!("unknown command '{command}'")),
        };
        if let Err(message) = result {
            writeln!(out, "info string error: {message}")?;
        }
        Ok(true)
    }

    fn set_option(&mut self, args: &str) -> Result<(), String> {
        let rest = args
            .strip_prefix("name ")
            .ok_or("expected 'setoption name <id>'")?;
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
            Ok(())
        } else {
            Err(format!("unknown option '{name}'"))
        }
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
        for text in moves.split_whitespace() {
            let mv = position
                .parse_uci_move(text, self.chess960)
                .ok_or_else(|| format!("illegal move '{text}'"))?;
            position.make_move(mv);
        }
        self.position = position;
        Ok(())
    }

    fn go(&mut self, args: &str, out: &mut impl Write) -> Result<(), String> {
        let mut tokens = args.split_whitespace();
        if tokens.next() == Some("perft") {
            let depth = tokens
                .next()
                .and_then(|d| d.parse::<u32>().ok())
                .ok_or("expected 'go perft <depth>'")?;
            return self.perft(depth, out).map_err(|e| e.to_string());
        }
        // Search arrives with milestone 2; until then answer with a legal
        // move so GUIs and test harnesses keep working.
        let best = legal_moves(&self.position)
            .first()
            .copied()
            .unwrap_or_default();
        writeln!(out, "bestmove {}", best.uci(self.chess960)).map_err(|e| e.to_string())
    }

    /// Divide output in the format used by common perft debugging tools.
    fn perft(&self, depth: u32, out: &mut impl Write) -> io::Result<()> {
        let start = Instant::now();
        let split = divide(&self.position, depth);
        let total: u64 = split.iter().map(|&(_, n)| n).sum();
        let elapsed = start.elapsed();
        for (mv, nodes) in &split {
            writeln!(out, "{}: {nodes}", mv.uci(self.chess960))?;
        }
        writeln!(out, "\nNodes searched: {total}")?;
        writeln!(
            out,
            "info string time {} ms, {:.0} knps",
            elapsed.as_millis(),
            total as f64 / elapsed.as_secs_f64().max(1e-9) / 1e3
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(commands: &[&str]) -> (Uci, String) {
        let mut uci = Uci::default();
        let mut out = Vec::new();
        for c in commands {
            uci.handle(c, &mut out).unwrap();
        }
        (uci, String::from_utf8(out).unwrap())
    }

    #[test]
    fn handshake() {
        let (_, out) = run(&["uci", "isready"]);
        assert!(out.contains("uciok") && out.contains("readyok"));
    }

    #[test]
    fn position_with_moves() {
        let (uci, out) = run(&["position startpos moves e2e4 e7e5 g1f3"]);
        assert!(out.is_empty(), "{out}");
        assert_eq!(
            uci.position.to_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
        );
    }

    #[test]
    fn invalid_input_keeps_state() {
        let (uci, out) = run(&[
            "position startpos moves e2e4",
            "position startpos moves e2e4 e2e4",
            "position fen nonsense",
            "frobnicate",
        ]);
        assert_eq!(out.matches("info string error").count(), 3, "{out}");
        assert_eq!(
            uci.position
                .piece_on("e4".parse().unwrap())
                .map(|p| p.to_char()),
            Some('P')
        );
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
