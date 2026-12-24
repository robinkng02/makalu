#!/usr/bin/env python3
"""Tune the search parameters by self-play (SPSA).

Usage:
    cargo build --release -p engine --features tune
    scripts/spsa.py ENGINE STATE.json [options]

Every iteration shifts all parameters at once by a random step up or down and
lets the engine play a few games against its mirror image, shifted the other
way. The parameters then move a little towards the winner. Single results are
almost pure noise; the drift over thousands of games is what counts.

The state is saved after every report, and a run continues where STATE.json
left off. The result must still prove itself in an SPRT test.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
FASTCHESS = TOOLS / "bin" / "fastchess"
BOOK = TOOLS / "books" / "8moves_v3.pgn"
OPTION = re.compile(r"option name (\w+) type spin default (-?\d+) min (-?\d+) max (-?\d+)$")

# Usual SPSA decay exponents, and the final learning rate used by fishtest.
ALPHA, GAMMA, FINAL_RATE = 0.602, 0.101, 0.002


def parameters(engine: Path) -> dict[str, dict]:
    """The tunable options; the step is a fraction of the range."""
    run = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True, check=True)
    found = {}
    for line in run.stdout.splitlines():
        match = OPTION.match(line)
        # Parameters are lower case, unlike the ordinary options.
        if match and match[1].islower():
            default, low, high = map(int, match.groups()[1:])
            found[match[1]] = {
                "default": default, "value": float(default), "min": low, "max": high,
                "step": max((high - low) / 14, 1.0),
            }
    return found


def play(engine: Path, sides: list[dict[str, int]], pairs: int, nodes: int, seed: int) -> int:
    """Wins minus losses of the first side."""
    command = [str(FASTCHESS)]
    for name, values in zip("AB", sides):
        command += ["-engine", f"cmd={engine}", f"name={name}"]
        command += [f"option.{key}={value}" for key, value in values.items()]
    command += [
        "-each", "proto=uci", "tc=inf", f"nodes={nodes}", "option.Hash=8",
        "-openings", f"file={BOOK}", "format=pgn", "order=random", "-srand", str(seed),
        "-repeat", "-rounds", str(pairs), "-concurrency", "1", "-autosaveinterval", "0",
        "-draw", "movenumber=40", "movecount=8", "score=8",
        "-resign", "movecount=3", "score=600",
    ]
    with tempfile.TemporaryDirectory() as directory:
        run = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    games = re.findall(r"^Games: (\d+), Wins: (\d+), Losses: (\d+)", run.stdout, re.M)
    if not games or int(games[-1][0]) != 2 * pairs:
        raise RuntimeError(f"match failed:\n{run.stdout[-2000:]}{run.stderr[-500:]}")
    return int(games[-1][1]) - int(games[-1][2])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine", type=Path, help="binary built with the feature 'tune'")
    parser.add_argument("state", type=Path)
    parser.add_argument("--games", type=int, default=40_000)
    parser.add_argument("--pairs", type=int, default=4, help="game pairs per iteration")
    parser.add_argument("--nodes", type=int, default=25_000, help="per move")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--report", type=int, default=100, help="iterations between reports")
    args = parser.parse_args()
    engine = args.engine.resolve()

    if args.state.exists():
        state = json.loads(args.state.read_text())
    else:
        state = {"pairs": 0, "parameters": parameters(engine)}
    params = state["parameters"]
    if not params:
        sys.exit("no tunable parameters: build with --features tune")
    total = args.games // 2
    stability = total / 10

    def start(pool: ThreadPoolExecutor):
        flips = {name: random.choice((-1, 1)) for name in params}
        shrink = (total / (state["pairs"] + 1)) ** GAMMA
        sides = [
            {
                name: round(min(max(p["value"] + sign * flips[name] * p["step"] * shrink, p["min"]), p["max"]))
                for name, p in params.items()
            }
            for sign in (1, -1)
        ]
        seed = random.randrange(1 << 31)
        return pool.submit(play, engine, sides, args.pairs, args.nodes, seed), flips

    began, first, done = time.monotonic(), state["pairs"], 0
    with ThreadPoolExecutor(args.concurrency) as pool:
        running = dict(start(pool) for _ in range(args.concurrency))
        while running:
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                flips = running.pop(future)
                result = future.result()
                state["pairs"] += args.pairs
                k = state["pairs"]
                rate = FINAL_RATE * ((stability + total) / (stability + k)) ** ALPHA
                rate *= (k / total) ** GAMMA
                for name, p in params.items():
                    value = p["value"] + rate * p["step"] * result * flips[name]
                    p["value"] = min(max(value, p["min"]), p["max"])
                done += 1
                if k + len(running) * args.pairs < total:
                    running.update([start(pool)])
                if done % args.report == 0 or not running:
                    args.state.write_text(json.dumps(state, indent=1))
                    speed = 2 * (k - first) / (time.monotonic() - began)
                    print(f"{2 * k} of {args.games} games, {speed:.1f} games/s", flush=True)
                    print("  " + "  ".join(f"{n} {p['value']:.0f}" for n, p in params.items()), flush=True)


if __name__ == "__main__":
    main()
