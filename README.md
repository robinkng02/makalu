# Makalu

<img src="assets/makalu.png" alt="Makalu logo" width="160">

Makalu is a UCI chess engine (standard chess and Chess960), written in Rust. Up to version 0.4.0 it was called Kingster.

Its evaluation is a neural network trained only on games Makalu played against itself. In our own matches against rated engines (one thread) it reaches about 3590 Elo on the CCRL scale; it has no official rating yet.

## Installation

Download the file for your system from the [releases](../../releases):

| System | File |
|---|---|
| Windows | `makalu-VERSION-windows-x86-64-v3.exe` |
| Linux | `makalu-VERSION-linux-x86-64-v3` |
| macOS (Apple silicon) | `makalu-VERSION-macos-apple-silicon` |

The Windows and Linux versions need a processor with AVX2 (Intel since 2013, AMD since 2015); for older ones, build Makalu yourself with `cargo build --release`.

Makalu has no window of its own: add the file as a UCI engine in a chess program such as En Croissant, Cute Chess or Arena. On Linux and macOS, make it executable first with `chmod +x FILE`. macOS blocks programs without a paid signature; `xattr -d com.apple.quarantine FILE` allows this one.

| UCI option | Meaning |
|---|---|
| `Hash` | Memory for the transposition table in MB |
| `Threads` | Number of search threads |
| `Move Overhead` | Time in ms kept back per move for delays of the GUI or network |
| `UCI_Chess960` | Chess960 castling |

## Layout

| Crate | Purpose |
|---|---|
| `crates/chess-core` | Rules: types, bitboards, attack tables, position, legal move generation, FEN, perft |
| `crates/search` | Search, neural network evaluation (`makalu.nnue`), time management (no I/O) |
| `crates/datagen` | Self-play training data for the evaluation network |
| `crates/engine` | Binary `makalu`: UCI protocol (search on its own thread), benchmark |

`chess-core/build.rs` generates the magic-bitboard and square-relation tables at build time, so there is no runtime initialisation and no global mutable state.

Key design decisions:
- **Legal move generation** (pins, check masks, explicit en-passant check), split into noisy and quiet moves for staged generation in search.
- **Copy-make**: `Position` is a ~160-byte `Copy` value; there is no unmake to get out of sync.
- **Castling as "king takes own rook"**: one code path for standard chess and Chess960.
- Debug builds verify all invariants (bitboards, mailbox, incremental Zobrist hash, checkers) after every move.

## Commands

```sh
cargo test                                         # unit tests + shallow perft (debug, invariants on)
cargo test --release -p chess-core -- --ignored    # full perft suite
cargo build --release
./scripts/build-release.sh native makalu            # fastest build: tuned to this CPU and profile-guided
./target/release/makalu bench [depth]              # search benchmark: "<nodes> nodes <nps> nps"
./target/release/makalu perftbench                 # move generation benchmark, fails on wrong counts
./target/release/makalu datagen <file> <positions> [threads] [seed]   # self-play training data
./target/release/makalu rescore <in> <out> <nodes> <threads>          # re-evaluate training data
./target/release/makalu                            # UCI mode
```

Extra commands in UCI mode: `go perft <depth>` (divide output), `d` (print the board), `eval` (static evaluation).

## Training a network

```sh
python3 -m venv tools/venv && tools/venv/bin/pip install -r training/requirements.txt
./target/release/makalu datagen data/NAME.bin 20000000 12 1    # positions, threads, seed
tools/venv/bin/python training/train.py nets/NAME data/NAME.bin  # writes nets/NAME.nnue
```

To use a network, copy it to `crates/search/makalu.nnue` and rebuild; it is embedded in the binary.

All training data comes from Makalu's own self-play.

## Testing changes (SPRT)

```sh
./scripts/setup-tools.sh            # once: builds fastchess, downloads the opening book into tools/
./scripts/sprt.py dev               # working tree vs. dev, gainer bounds [0, 5]
./scripts/sprt.py main dev --elo0 -5 --elo1 0   # non-regression test between two revisions

cargo build --release -p engine --features tune
./scripts/spsa.py target/release/makalu spsa.json   # tunes the search parameters by self-play
```

Every change that affects playing strength is merged only after passing an SPRT test. The bench node count is a fingerprint of the search: it changes only when search behaviour changes, so commits that modify the search state it in the message (`Bench: <nodes>`).

## Git workflow

- `main`: stable state, updated by merging `dev` at milestones.
- `dev`: integration branch; day-to-day work happens here (short-lived feature branches when useful).
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `docs:`, `chore:`).
- A tag `vX.Y.Z` makes GitHub build the binaries for all systems and put them into a draft release.

## License

Makalu, including its network, is licensed under the [GNU General Public License, version 3](LICENSE).
