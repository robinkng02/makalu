#!/usr/bin/env python3
"""Find positions that a short search misjudges, by comparing it with a long one.

Usage, with the training data of `makalu datagen`:
    training/misjudged.py sample all|opposite-wings COUNT SEED sample.bin DATA.bin...
    makalu rescore sample.bin short.bin 5000 THREADS
    makalu rescore sample.bin medium.bin 50000 THREADS
    training/misjudged.py select short.bin medium.bin suspects.bin
    makalu rescore suspects.bin long.bin 500000 THREADS
    training/misjudged.py compare suspects.bin long.bin > data/NAME.fens

`sample` draws COUNT positions and keeps those of the given kind. For a kind
that is misjudged often, the last two steps can be left out:
    training/misjudged.py fens suspects.bin > data/NAME.fens

Both scores come from the engine itself. Self-play from these positions
(`makalu datagen ... NAME.fens`) shows the network how they really end. It
finds misjudgements that no game reveals, because both sides share them; for
the others see hard_openings.py.

About 3 % of all positions are misjudged. The medium search finds almost half
of them at a tenth of the cost. Positions whose game ended differently from
what the score said are no better candidates: they contain fewer.

Opposite wings are middlegames without a clear advantage where the kings have
castled to different sides. They are misjudged twice as often as the same kind
of position with both kings on one side.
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
# Largest score, in centipawns, of a position without a clear advantage.
BALANCED = 200
# Records are in the order of the games. Neighbours show the same misjudgement.
APART = 64


def expected(score: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-score.astype(np.float64) / SCALE))


def find(records: np.ndarray, piece: str) -> tuple[np.ndarray, np.ndarray]:
    """Whether each record has the piece (upper case: side to move), and the square of the first one."""
    code = "pnbrqk".index(piece.lower()) + 8 * piece.islower()
    matches = np.empty((len(records), 32), bool)
    matches[:, 0::2] = records["pieces"] & 15 == code
    matches[:, 1::2] = records["pieces"] >> 4 == code
    occupied = records["occupied"].copy().view(np.uint8).reshape(-1, 8)
    order = np.unpackbits(occupied, axis=1, bitorder="little").cumsum(1, dtype=np.uint8)
    return matches.any(1), (order == matches.argmax(1)[:, None] + 1).argmax(1)


def opposite_wings(records: np.ndarray) -> np.ndarray:
    (_, own), (_, other) = find(records, "K"), find(records, "k")
    castled = (own // 8 <= 1) & (other // 8 >= 6)
    apart = (own % 8 <= 2) & (other % 8 >= 5) | (own % 8 >= 5) & (other % 8 <= 2)
    balanced = np.abs(records["score"].astype(int)) <= BALANCED
    return castled & apart & balanced & find(records, "Q")[0] & find(records, "q")[0]


KINDS = {"all": lambda records: np.ones(len(records), bool), "opposite-wings": opposite_wings}


def sample(kind: str, count: int, seed: int, output: str, inputs: list[str]) -> None:
    rng = np.random.default_rng(seed)
    chosen = []
    for path in inputs:
        data = np.memmap(path, RECORD, "r")
        blocks = len(data) // APART
        starts = np.sort(rng.choice(blocks, min(blocks, count // len(inputs)), replace=False)) * APART
        drawn = data[starts + rng.integers(APART, size=len(starts))]
        chosen.append(drawn[KINDS[kind](drawn)])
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


def fens(path: str) -> None:
    for record in np.fromfile(path, RECORD):
        print(fen(record))


def compare(short: str, long: str) -> None:
    records, difference = read_both(short, long)
    misjudged = records[difference >= MISJUDGED]
    for record in misjudged:
        print(fen(record))
    print(f"{len(misjudged)} of {len(records)} positions misjudged", file=sys.stderr)


def main() -> int:
    match sys.argv[1:]:
        case ["sample", kind, count, seed, output, *inputs] if kind in KINDS and inputs:
            sample(kind, int(count), int(seed), output, inputs)
        case ["select", short, medium, output]:
            select(short, medium, output)
        case ["compare", short, long]:
            compare(short, long)
        case ["fens", path]:
            fens(path)
        case _:
            sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
