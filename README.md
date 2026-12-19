# Chess Engine

UCI chess engine (standard chess and Chess960), written in Rust.

## Layout

| Crate | Purpose |
|---|---|
| `crates/chess-core` | Rules: types, bitboards, attack tables, position, legal move generation, FEN, perft |
| `crates/search` | Search, evaluation, time management (no I/O) |
| `crates/engine` | Binary: UCI protocol (search on its own thread), benchmark |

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
./target/release/engine bench                      # perft speed benchmark, fails on wrong counts
./target/release/engine                            # UCI mode
```

UCI options: `Move Overhead`, `UCI_Chess960`. Extras: `go perft <depth>` (divide output), `d` (print the board), `eval` (static evaluation).

## Git workflow

- `main`: stable state, updated by merging `dev` at milestones.
- `dev`: integration branch; day-to-day work happens here (short-lived feature branches when useful).
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `docs:`, `chore:`).
