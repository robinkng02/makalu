#!/usr/bin/env python3
"""Collect positions from which the engine lost without seeing it coming.

Usage:
    training/hard_openings.py GAMES.pgn... > data/NAME.fens

Reads games of the engine's own matches as fastchess writes them, with a score
from the mover's view after every move. A collapse is a position the later
loser still scored as about equal, while it saw itself clearly lost a few moves
later. Self-play from positions at and before such points
(`makalu datagen ... NAME.fens`) teaches the network the signs, both for the
side to defend and for the side to attack.

Needs python-chess (`pip install 'chess>=2'`).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import chess.pgn

EQUAL = -0.3
LOST = -2.0
# The loser's moves between the two scores.
WITHIN = 8
# Plies before the collapse at which self-play starts.
DISTANCES = range(0, 25, 3)
SCORE = re.compile(r"([+-]?)(M?)([\d.]+)/")


def score_of(comment: str) -> float | None:
    """Score of a move in pawns; None for book moves."""
    match = SCORE.match(comment.strip())
    if not match:
        return None
    sign = -1 if match[1] == "-" else 1
    return sign * (100.0 if match[2] else float(match[3]))


def collapse(scores: list[tuple[int, float]]) -> int | None:
    """Ply of the last "about equal" before the loser saw the loss.

    `scores` are the loser's own, with their plies.
    """
    for i in range(len(scores) - 1, -1, -1):
        ply, score = scores[i]
        if score >= EQUAL:
            later = [s for _, s in scores[i + 1 : i + 1 + WITHIN]]
            return ply if min(later, default=0.0) <= LOST else None
    return None


def positions(game: chess.pgn.Game) -> list[str]:
    result = game.headers.get("Result")
    if result not in ("1-0", "0-1") or "time" in game.headers.get("Termination", ""):
        return []
    loser = chess.BLACK if result == "1-0" else chess.WHITE
    # Position before each move; book moves have no score.
    fens, scores, first = [], [], None
    board = game.board()
    for ply, node in enumerate(game.mainline()):
        fens.append(board.fen(en_passant="legal"))
        score = score_of(node.comments[0]) if node.comments else None
        if score is not None:
            first = ply if first is None else first
            if board.turn == loser:
                scores.append((ply, score))
        board.push(node.move)
    end = collapse(scores)
    return [] if end is None else [fens[end - d] for d in DISTANCES if end - d >= first]


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    seen: set[str] = set()
    games = collapsed = 0
    for path in map(Path, sys.argv[1:]):
        with path.open(errors="replace") as pgn:
            while game := chess.pgn.read_game(pgn):
                games += 1
                found = positions(game)
                collapsed += bool(found)
                for fen in found:
                    # The move counters do not make a position different.
                    key = fen.rsplit(" ", 2)[0]
                    if key not in seen:
                        seen.add(key)
                        print(fen)
    print(f"{games} games, {collapsed} collapses, {len(seen)} positions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
