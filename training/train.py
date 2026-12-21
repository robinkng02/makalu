#!/usr/bin/env python3
"""Train an evaluation network on self-play data.

Usage:
    tools/venv/bin/python training/train.py nets/NAME DATA.bin [DATA.bin ...] [options]

Writes NAME.nnue (quantised, for the engine) and NAME.pt (float weights).

Architecture: (768 -> HIDDEN) x 2 -> 1 with SCReLU activation. The 768 inputs
are piece type x own/opponent x square. The same first layer sees the board
once from each side; the side to move's half always comes first.

The input format is documented in crates/datagen/src/record.rs.
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

RECORD_SIZE = 32
INPUTS = 768
MAGIC = b"KNNUE001"

# Centipawns per logit: sigmoid(score / SCALE) is the expected game result.
# Fits the self-play data (+100 cp scores 62 %, +300 cp scores 81 %).
SCALE = 200
# Quantisation factors of the first layer and of the output weights.
QA = 255
QB = 64
# Keeps a clamped activation times an output weight within 16 bits.
MAX_WEIGHT = 1.98


class Network(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.features = nn.Linear(INPUTS, hidden)
        self.output = nn.Linear(2 * hidden, 1)
        # Only ~2-32 of the 768 inputs are active at a time.
        nn.init.uniform_(self.features.weight, -0.1, 0.1)

    def forward(self, own: Tensor, other: Tensor) -> Tensor:
        """Expected result as a logit, from the side to move's view."""
        both = torch.cat([self.features(own), self.features(other)], dim=1)
        return self.output(both.clamp(0, 1).square()).squeeze(1)

    @torch.no_grad()
    def clip(self) -> None:
        for p in (self.features.weight, self.output.weight):
            p.clamp_(-MAX_WEIGHT, MAX_WEIGHT)


def decode(records: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Bytes (n, 32) -> inputs of both perspectives, score, game result."""
    n, device = len(records), records.device
    r = records.int()
    shifts = torch.arange(8, device=device, dtype=torch.int32)
    occupied = ((r[:, :8, None] >> shifts) & 1).reshape(n, 64)
    # The k-th occupied square belongs to the k-th nibble.
    nibbles = torch.stack([r[:, 8:24] & 15, r[:, 8:24] >> 4], dim=2).reshape(n, 32)
    order = (occupied.cumsum(1) - 1).clamp(min=0)
    piece = nibbles.gather(1, order.long())
    plane = (piece & 7) + 6 * (piece >> 3)
    # Empty squares go to a 13th plane that is dropped.
    plane = torch.where(occupied == 1, plane, 12).long()
    board = torch.zeros(n, 13, 64, device=device)
    board.scatter_(1, plane[:, None, :], 1.0)
    own = board[:, :12].reshape(n, 2, 6, 8, 8)
    # The other side sees colours swapped and ranks mirrored.
    other = own.flip(1, 3)

    score = r[:, 24] | (r[:, 25] << 8)
    score = torch.where(score >= 1 << 15, score - (1 << 16), score)
    return own.reshape(n, INPUTS), other.reshape(n, INPUTS), score.float(), r[:, 26].float() / 2


def loss_of(net: Network, records: Tensor, wdl: float) -> Tensor:
    own, other, score, result = decode(records)
    target = (1 - wdl) * torch.sigmoid(score / SCALE) + wdl * result
    return (torch.sigmoid(net(own, other)) - target).square().mean()


def load(paths: list[Path]) -> np.ndarray:
    parts = []
    for path in paths:
        # A run in progress or cut short may end in a partial record.
        count = path.stat().st_size // RECORD_SIZE
        parts.append(np.fromfile(path, np.uint8, count * RECORD_SIZE).reshape(-1, RECORD_SIZE))
    return np.concatenate(parts)


def quantise(net: Network) -> dict[str, np.ndarray]:
    def q(t: Tensor, factor: int, dtype: type) -> np.ndarray:
        values = np.round(t.detach().cpu().double().numpy() * factor)
        info = np.iinfo(dtype)
        assert info.min <= values.min() and values.max() <= info.max, "quantisation overflow"
        return values.astype(dtype)

    return {
        "feature_weights": q(net.features.weight.T, QA, np.int16),  # [768][hidden]
        "feature_biases": q(net.features.bias, QA, np.int16),
        "output_weights": q(net.output.weight[0], QB, np.int16),  # own half, other half
        "output_bias": q(net.output.bias, QA * QB, np.int32),
    }


def quantised_eval(weights: dict[str, np.ndarray], own: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Integer reference of the engine's inference, in centipawns."""
    halves = [
        x.astype(np.int64) @ weights["feature_weights"] + weights["feature_biases"]
        for x in (own, other)
    ]
    assert max(np.abs(h).max() for h in halves) < 1 << 15, "accumulator overflow"
    active = np.clip(np.concatenate(halves, axis=1), 0, QA).astype(np.int64)
    total = (active * active) @ weights["output_weights"].astype(np.int64)
    # Division truncates towards zero, as in Rust.
    total = np.trunc(total / QA).astype(np.int64) + weights["output_bias"]
    return np.trunc(total * SCALE / (QA * QB)).astype(np.int64)


def save(net: Network, name: Path) -> dict[str, np.ndarray]:
    weights = quantise(net)
    with open(name.with_name(name.name + ".nnue"), "wb") as f:
        f.write(MAGIC + struct.pack("<II", net.features.out_features, SCALE))
        for array in weights.values():
            f.write(array.astype(array.dtype.newbyteorder("<")).tobytes())
    torch.save(net.state_dict(), name.with_name(name.name + ".pt"))
    return weights


def material_report(net: Network, device: torch.device) -> str:
    """Start position with one of the opponent's pieces removed."""
    back = [3, 1, 2, 4, 5, 2, 1, 3]
    own = {**dict(enumerate(back)), **{8 + f: 0 for f in range(8)}}
    their = {56 + f: p for f, p in enumerate(back)} | {48 + f: 0 for f in range(8)}
    boards = []
    for removed in (None, 51, 57, 58, 56, 59):
        x = torch.zeros(2, 6, 64)
        for side, pieces in enumerate((own, their)):
            for square, piece in pieces.items():
                x[side, piece, square] = float(not (side == 1 and square == removed))
        boards.append(x)
    x = torch.stack(boards).reshape(-1, 2, 6, 8, 8).to(device)
    with torch.no_grad():
        cp = net(x.flatten(1), x.flip(1, 3).flatten(1)) * SCALE
    names = ("start", "+pawn", "+knight", "+bishop", "+rook", "+queen")
    return "  ".join(f"{name} {value:+.0f}" for name, value in zip(names, cp.tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", type=Path, help="output path without extension")
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16_384)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wdl", type=float, default=0.3, help="weight of the game result vs. the search score")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.name.with_name(args.name.name + ".nnue").exists():
        sys.exit(f"{args.name}.nnue exists already")
    args.name.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )
    records = torch.from_numpy(load(args.data))
    # Positions of one game are neighbours and nearly identical. Holding out
    # a contiguous block keeps validation games out of the training set.
    held_out = min(len(records) // 20, 500_000)
    validation = records[-held_out:].to(device)
    training = records[:-held_out].to(device)
    print(f"{len(training):,} training and {held_out:,} validation positions on {device}", flush=True)

    net = Network(args.hidden).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps = len(training) // args.batch
    if steps == 0:
        sys.exit("less than one batch of data")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, args.epochs * steps, eta_min=args.lr / 100
    )

    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        order = torch.randperm(len(training), device=device)
        total = torch.zeros((), device=device)
        for step in range(steps):
            batch = training[order[step * args.batch : (step + 1) * args.batch]]
            loss = loss_of(net, batch, args.wdl)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            net.clip()
            total += loss.detach()
        with torch.no_grad():
            parts = validation.split(args.batch)
            val = sum(loss_of(net, part, args.wdl) * len(part) for part in parts) / held_out
            # Waits for the GPU, so the time below is real.
            val = val.item()
        secs = time.monotonic() - start
        print(
            f"epoch {epoch:3}  train {total.item() / steps:.6f}  validation {val:.6f}"
            f"  {steps * args.batch / secs / 1e6:.2f} M/s",
            flush=True,
        )

    weights = save(net, args.name)
    print(material_report(net, device))

    sample = validation[:20_000]
    own, other, _, _ = decode(sample)
    with torch.no_grad():
        exact = (net(own, other) * SCALE).cpu().numpy()
    integer = quantised_eval(weights, own.cpu().numpy(), other.cpu().numpy())
    error = np.abs(exact - integer)
    print(f"quantisation error: mean {error.mean():.2f} cp, max {error.max():.1f} cp")


if __name__ == "__main__":
    main()
