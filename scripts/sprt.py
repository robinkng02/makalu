#!/usr/bin/env python3
"""Run an SPRT match between two versions of the engine.

Usage:
    scripts/sprt.py BASE [DEV] [options]

BASE and DEV are git revisions (branch, tag, commit). DEV defaults to the
working tree, including uncommitted changes. Builds of commits are cached in
tools/engines/, match PGNs are written to tools/results/.

Typical bounds (normalized Elo):
    gainer (new feature)        --elo0 0  --elo1 5   (early on: --elo1 10)
    non-regression (refactor)   --elo0 -5 --elo1 0

Requires scripts/setup-tools.sh to have been run once.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
FASTCHESS = TOOLS / "bin" / "fastchess"
ENGINES = TOOLS / "engines"
RESULTS = TOOLS / "results"
DEFAULT_BOOK = TOOLS / "books" / "8moves_v3.pgn"
WORKTREE = "WORKTREE"


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def cargo_build(source: Path, target_dir: Path) -> Path:
    env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}
    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "-p", "engine"],
        cwd=source,
        env=env,
        check=True,
    )
    # The binary was renamed twice and the shared target directory may hold
    # all of them, so ask the manifest. It has a [[bin]] section since the
    # first rename.
    manifest = (source / "crates" / "engine" / "Cargo.toml").read_text()
    match = re.search(r'\[\[bin\]\]\s*name = "(.+?)"', manifest)
    binary = match[1] if match else "engine"
    return target_dir / "release" / binary


def build(rev: str) -> tuple[Path, str]:
    """Builds `rev` and returns (binary path, label)."""
    ENGINES.mkdir(parents=True, exist_ok=True)

    if rev == WORKTREE:
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
        label = git("rev-parse", "--short=8", "HEAD") + ("-dirty" if dirty else "")
        dest = ENGINES / f"engine-{label}"
        shutil.copy2(cargo_build(ROOT, ROOT / "target"), dest)
        return dest, label

    sha = git("rev-parse", "--verify", f"{rev}^{{commit}}")
    label = sha[:8]
    dest = ENGINES / f"engine-{label}"
    if dest.exists():
        return dest, label

    with tempfile.TemporaryDirectory(dir=TOOLS) as tmp:
        checkout = Path(tmp) / "checkout"
        git("worktree", "add", "--detach", "--quiet", str(checkout), sha)
        try:
            shutil.copy2(cargo_build(checkout, TOOLS / "target"), dest)
        finally:
            git("worktree", "remove", "--force", str(checkout))
    return dest, label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("base", help="baseline git revision")
    parser.add_argument("dev", nargs="?", default=WORKTREE, help="test revision (default: working tree)")
    parser.add_argument("--tc", default="8+0.08", help="time control, seconds+increment (default: 8+0.08)")
    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=5.0)
    parser.add_argument("--rounds", type=int, default=20_000, help="upper bound on game pairs")
    parser.add_argument("--concurrency", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--allow-battery", action="store_true", help="run without a power supply")
    parser.add_argument("--book", type=Path, default=DEFAULT_BOOK)
    return parser.parse_args()


def on_battery() -> bool:
    if sys.platform != "darwin":
        return False
    status = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True)
    return "Battery Power" in status.stdout


def main() -> int:
    args = parse_args()
    if on_battery() and not args.allow_battery:
        sys.exit("running on battery: plug in, or pass --allow-battery")
    if not FASTCHESS.exists():
        sys.exit("fastchess not found: run scripts/setup-tools.sh first")
    if not args.book.exists():
        sys.exit(f"opening book not found: {args.book}")

    base, base_label = build(args.base)
    dev, dev_label = build(args.dev)
    print(f"dev:  {dev_label}\nbase: {base_label}", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    pgn = RESULTS / f"{stamp}_{dev_label}_vs_{base_label}.pgn"
    book_format = "epd" if args.book.suffix == ".epd" else "pgn"

    command = [
        str(FASTCHESS),
        "-engine", f"cmd={dev}", f"name=dev-{dev_label}",
        "-engine", f"cmd={base}", f"name=base-{base_label}",
        "-each", "proto=uci", f"tc={args.tc}",
        "-openings", f"file={args.book}", f"format={book_format}", "order=random",
        "-repeat",
        "-rounds", str(args.rounds),
        "-concurrency", str(args.concurrency),
        "-sprt", f"elo0={args.elo0}", f"elo1={args.elo1}",
        "alpha=0.05", "beta=0.05", "model=normalized",
        "-ratinginterval", "50",
        "-autosaveinterval", "0",
        "-recover",
        "-pgnout", f"file={pgn}",
    ]
    return subprocess.run(command, cwd=RESULTS).returncode


if __name__ == "__main__":
    sys.exit(main())
