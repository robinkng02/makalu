#!/usr/bin/env python3
"""Collect positions from which a game went worse than the engine thought.

Usage:
    training/hard_openings.py collapses|missed-wins GAMES.pgn... > data/NAME.fens

Reads games of the engine's own matches as fastchess writes them, with a score
from the mover's view after every move. There are two kinds of misjudgement:

- collapses: the later loser still scored the position as about equal and saw
  itself clearly lost a few moves later;
- missed wins: a side that did not win scored the position as clearly won and
  saw itself about equal a few moves later.

Self-play from positions at and before such points (`makalu datagen ...
NAME.fens`) teaches the network the signs, for both sides. For misjudgements
that no game reveals, see misjudged.py.

Needs python-chess (`pip install 'chess>=2'`).
"""

from __future__ import annotations

import re
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import chess.pgn

# Scores before and after a misjudgement, in pawns.
KINDS = {"collapses": (-0.3, -2.0), "missed-wins": (2.0, 0.3)}
# The side's own moves between the two scores.
WITHIN = 8
# Plies before the misjudgement at which self-play starts.
DISTANCES = range(0, 25, 3)
SCORE = re.compile(r"([+-]?)(M?)([\d.]+)/")


def score_of(comment: str) -> float | None:
    """Score of a move in pawns; None for book moves."""
    match = SCORE.match(comment.strip())
    if not match:
        return None
    sign = -1 if match[1] == "-" else 1
    return sign * (100.0 if match[2] else float(match[3]))


def drop(scores: list[tuple[int, float]], before: float, after: float) -> int | None:
    """Ply of the last score of at least `before`, if one of at most `after` follows soon.

    `scores` are those of one side, with their plies.
    """
    for i in range(len(scores) - 1, -1, -1):
        ply, score = scores[i]
        if score >= before:
            later = [s for _, s in scores[i + 1 : i + 1 + WITHIN]]
            return ply if later and min(later) <= after else None
    return None


def misjudgements(game: chess.pgn.Game, kind: str) -> list[int]:
    """Plies of the misjudgements, at most one for each side."""
    result = game.headers.get("Result")
    if result not in ("1-0", "0-1", "1/2-1/2") or "time" in game.headers.get("Termination", ""):
        return []
    winner = {"1-0": chess.WHITE, "0-1": chess.BLACK}.get(result)
    first = game.board().turn
    sides: dict[bool, list[tuple[int, float]]] = {chess.WHITE: [], chess.BLACK: []}
    for ply, node in enumerate(game.mainline()):
        score = score_of(node.comments[0]) if node.comments else None
        if score is not None:
            sides[first ^ bool(ply % 2)].append((ply, score))
    lost = {side for side in sides if winner == (not side)}
    not_won = {side for side in sides if winner != side}
    plies = [drop(sides[side], *KINDS[kind]) for side in (lost if kind == "collapses" else not_won)]
    return [ply for ply in plies if ply is not None]


def positions(game: chess.pgn.Game, plies: list[int]) -> list[str]:
    """Positions at and before the given plies."""
    wanted = {ply - d for ply in plies for d in DISTANCES}
    fens = []
    board = game.board()
    for ply, node in enumerate(game.mainline() if wanted else ()):
        # Book moves have no score.
        if ply in wanted and node.comments and score_of(node.comments[0]) is not None:
            fens.append(board.fen(en_passant="legal"))
        board.push(node.move)
    return fens


def read(kind: str, path: Path) -> tuple[int, int, list[str]]:
    games, hits, fens = 0, 0, []
    with path.open(errors="replace") as pgn:
        while game := chess.pgn.read_game(pgn):
            plies = misjudgements(game, kind)
            games += 1
            hits += bool(plies)
            fens += positions(game, plies)
    return games, hits, fens


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in KINDS:
        sys.exit(__doc__)
    kind, *paths = sys.argv[1:]
    seen: set[str] = set()
    games = hits = 0
    with Pool() as pool:
        for some_games, some_hits, fens in pool.imap(partial(read, kind), map(Path, paths)):
            games += some_games
            hits += some_hits
            for fen in fens:
                # The move counters do not make a position different.
                key = fen.rsplit(" ", 2)[0]
                if key not in seen:
                    seen.add(key)
                    print(fen)
    print(f"{games} games, {hits} with {kind}, {len(seen)} positions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
