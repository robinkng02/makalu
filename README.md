<div align="center">

<img src="assets/makalu.png" alt="Makalu: a rook whose battlements are a mountain" width="180">

# Makalu

A strong UCI chess engine written in Rust, with a neural network trained only on its own games.

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)

[Download](../../releases/latest) · [Usage](#usage) · [How it works](#how-it-works) · [Development](#development)

</div>

Makalu is named after the pyramid-shaped mountain in the Himalayas, the fifth highest in the world. It plays standard chess and Chess960.

**Strength:** about 3570 Elo on the CCRL Blitz scale (version 0.7.0, one thread). This is our own estimate from 300 games (2 min + 1 s per move, adjusted to CCRL's reference computer) against ten engines rated between 3525 and 3649 there, with an uncertainty of about ±30; Makalu has no official rating yet.

In direct games, the search and network of version 0.8.0 beat 0.7.0 by about 34 Elo (±9, 800 games at 40 s + 0.4 s per move). Less is to be expected against other engines; 0.8.0 has not been rated against them yet.

## Installation

Download the file for your system from the [latest release](../../releases/latest):

| System | File |
|---|---|
| Windows | `makalu-VERSION-windows-x86-64-v3.exe` |
| Linux | `makalu-VERSION-linux-x86-64-v3` |
| Linux and Android (64-bit ARM) | `makalu-VERSION-linux-android-arm64` |
| macOS (Apple silicon) | `makalu-VERSION-macos-apple-silicon` |

The two x86-64 files need a processor with AVX2 (most since 2013 from Intel and 2015 from AMD). For anything else, [build Makalu yourself](#building).

On Linux and macOS, make the file executable with `chmod +x FILE`. macOS also blocks programs without a paid signature; `xattr -d com.apple.quarantine FILE` allows this one.

## Usage

Makalu has no board of its own. Add the file as a UCI engine to a chess program such as [En Croissant](https://encroissant.org), [Cute Chess](https://github.com/cutechess/cutechess) or Arena.

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 16 | Memory for the transposition table in MB; more helps in longer games |
| `Threads` | 1 | Search threads, at most one per processor core |
| `MultiPV` | 1 | How many of the best moves to show with a score and a line; for analysis, costs strength in games |
| `Ponder` | false | Tells the GUI that Makalu can think on the opponent's time |
| `Move Overhead` | 10 | Time in ms kept back per move; raise it for online play |
| `Contempt` | 0 | How much a draw counts against Makalu, in centipawns |
| `UCI_Chess960` | false | Chess960 castling |

Makalu has no opening book of its own and does not use endgame tablebases.

In a terminal, Makalu also understands `d` (show the board), `eval` (evaluate the position) and `go perft <depth>`.

## How it works

- **Search:** alpha-beta with iterative deepening, a lock-free transposition table shared by all threads, and selective search: null-move pruning, late move reductions, singular extensions, ProbCut and others.
- **Evaluation:** a small, efficiently updated neural network (NNUE), (768 → 1024) × 2 → 8, embedded in the program.
- **Training data:** only positions from games Makalu played against itself, scored by its own search. No games or evaluations of other engines are used.
- **Testing:** changes that affect playing strength go through a statistical test (SPRT) over up to several thousand games, and most are kept only if they pass. The results, including the few accepted without a clear one, are in the commit messages.

The code was written with Claude (AI) under the author's direction.

## Building

You need a current stable [Rust](https://rustup.rs) toolchain.

```sh
cargo build --release                       # target/release/makalu
```

For the fastest program, tuned to your processor and optimised with a profile of its own search:

```sh
rustup component add llvm-tools
./scripts/build-release.sh native makalu    # writes ./makalu
```

## Development

| Crate | Purpose |
|---|---|
| `crates/chess-core` | Rules: position, legal move generation, FEN, perft |
| `crates/search` | Search, evaluation (`makalu.nnue`) and time management |
| `crates/datagen` | Training data from self-play |
| `crates/engine` | The program `makalu`: UCI protocol and benchmarks |

```sh
cargo test                                         # unit tests, with all internal checks on
cargo test --release -p chess-core -- --ignored    # full move generation suite
./target/release/makalu bench                      # speed and node count
```

The node count of `bench` is a fingerprint of the search: it changes only when Makalu plays differently, so such commits state it as `Bench: <nodes>`.

### Testing a change

```sh
./scripts/setup-tools.sh            # once: match runner and opening book
./scripts/sprt.py dev               # working tree against dev
./scripts/sprt.py main dev --elo0 -5 --elo1 0   # is dev no weaker than main?
```

`scripts/spsa.py` tunes the search parameters by self-play (build with `--features tune`).

### Training a network

```sh
python3 -m venv tools/venv && tools/venv/bin/pip install -r training/requirements.txt
mkdir -p data nets
./target/release/makalu datagen data/NAME.bin 20000000 12 1       # positions, threads, seed
tools/venv/bin/python training/train.py nets/NAME data/NAME.bin   # writes nets/NAME.nnue
```

Copy the network to `crates/search/makalu.nnue` and rebuild to use it. `makalu rescore <in> <out> <nodes> <threads>` scores existing positions again with a stronger version.

Two scripts collect positions that the engine misjudges: `training/hard_openings.py` from match games that went worse than it thought, and `training/misjudged.py` by comparing short with long searches. With such a file as a fifth argument, `datagen` starts its games there.

### Contributing

Bug reports and pull requests are welcome. Please branch from `dev` and use [Conventional Commits](https://www.conventionalcommits.org/); `main` holds the released versions.

## License

Makalu, including its network, is licensed under the [GNU General Public License, version 3](LICENSE).
