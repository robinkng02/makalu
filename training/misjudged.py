#!/usr/bin/env python3
"""Find positions that a short search misjudges, by comparing it with a long one.

Usage, with the training data of `makalu datagen`:
    training/misjudged.py sample COUNT SEED sample.bin DATA.bin...
    makalu rescore sample.bin short.bin 5000 THREADS
    makalu rescore sample.bin medium.bin 50000 THREADS
    training/misjudged.py select short.bin medium.bin suspects.bin
    makalu rescore suspects.bin long.bin 500000 THREADS
    training/misjudged.py compare suspects.bin long.bin > data/NAME.fens

Both scores come from the engine itself. Self-play from these positions
(`makalu datagen ... NAME.fens`) shows the network how they really end. It
finds misjudgements that no game reveals, because both sides share them; for
the others see hard_openings.py.

About 3 % of all positions are misjudged. The medium search finds almost half
of them at a tenth of the cost. Positions whose game ended differently from
what the score said are no better candidates: they contain fewer.
"""

from __future__ import annotations

import sys

import numpy as np

RECORD = np.dtype([
    ("occupied", "<u8"), ("pieces", "u1", 16), ("score", "<i2"), ("result", "u1"),
    ("tactical", "u1"), ("ply", "<u2"), ("reserved", "u1", 2),
])
# Centipawns at which the expected result is 73 %.
SCALE = 400
# Difference of the expected results from which a position counts as misjudged.
MISJUDGED = 0.15
# The same for the medium search, which sees only part of the difference.
SUSPICIOUS = 0.075
# Records are in the order of the games. Neighbours show the same misjudgement.
APART = 64


def expected(score: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-score.astype(np.float64) / SCALE))


def sample(count: int, seed: int, output: str, inputs: list[str]) -> None:
    rng = np.random.default_rng(seed)
    chosen = []
    for path in inputs:
        data = np.memmap(path, RECORD, "r")
        blocks = len(data) // APART
        starts = np.sort(rng.choice(blocks, min(blocks, count // len(inputs)), replace=False)) * APART
        chosen.append(data[starts + rng.integers(APART, size=len(starts))])
    positions = np.concatenate(chosen)
    positions.tofile(output)
    print(f"{len(positions)} positions", file=sys.stderr)


def read_both(first: str, second: str) -> tuple[np.ndarray, np.ndarray]:
    """Records with the scores of the first file, and the differences of the expected results."""
    a, b = np.fromfile(first, RECORD), np.fromfile(second, RECORD)
    if not np.array_equal(a["occupied"], b["occupied"]):
        sys.exit("the files hold different positions")
    return a, np.abs(expected(a["score"]) - expected(b["score"]))


def select(short: str, medium: str, output: str) -> None:
    records, difference = read_both(short, medium)
    suspects = records[difference >= SUSPICIOUS]
    suspects.tofile(output)
    print(f"{len(suspects)} of {len(records)} positions suspicious", file=sys.stderr)


def fen(record: np.void) -> str:
    """As `decode` in crates/datagen/src/record.rs: White to move, castling rights assumed."""
    board = [""] * 64
    squares = [s for s in range(64) if int(record["occupied"]) >> s & 1]
    for n, square in enumerate(squares):
        nibble = int(record["pieces"][n // 2]) >> (4 * (n % 2)) & 15
        piece = "pnbrqk"[nibble & 7]
        board[square] = piece.upper() if nibble < 8 else piece
    rows = []
    for rank in range(7, -1, -1):
        row = "".join(piece or "." for piece in board[8 * rank : 8 * rank + 8])
        for n in range(8, 0, -1):
            row = row.replace("." * n, str(n))
        rows.append(row)
    rights = "".join(
        right for king, k, rook, r, right in ((4, "K", 7, "R", "K"), (4, "K", 0, "R", "Q"), (60, "k", 63, "r", "k"), (60, "k", 56, "r", "q"))
        if board[king] == k and board[rook] == r
    )
    return f"{'/'.join(rows)} w {rights or '-'} - 0 1"


def compare(short: str, long: str) -> None:
    records, difference = read_both(short, long)
    misjudged = records[difference >= MISJUDGED]
    for record in misjudged:
        print(fen(record))
    print(f"{len(misjudged)} of {len(records)} positions misjudged", file=sys.stderr)


def main() -> int:
    match sys.argv[1:]:
        case ["sample", count, seed, output, *inputs] if inputs:
            sample(int(count), int(seed), output, inputs)
        case ["select", short, medium, output]:
            select(short, medium, output)
        case ["compare", short, long]:
            compare(short, long)
        case _:
            sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
