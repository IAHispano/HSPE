"""Vibrato response: how much of a vibrato a tracker keeps, and how late it follows.

Each clip is a band-limited sawtooth whose F0 is f0 * 2 ** (depth / 1200 * sin(2 * pi * rate * t)),
rendered by `music` (https://github.com/ttm/music), so F0 is known exactly at every frame. A sine of
the same rate is fitted to the predicted cents:

  kept      fitted depth / true depth (1 = all of the vibrato, less = smoothed)
  delay     time shift of the fitted sine in ms (positive = late)
  rest      RMS of what the fit leaves over, in cents

Run from the repository root, with `music` installed (pip install music):
  python -m scripts.eval_vibrato --out vibrato.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from music.core.synths.frequency_path import bandlimited_frequency_path

from hspe import HSPE

SR = 16000
HOP = 160
SECONDS = 3.0
EDGE = 0.4  # seconds left out at each end
PITCHES_HZ = (110.0, 220.0, 440.0, 880.0)
RATES_HZ = (3.0, 5.0, 7.0, 9.0, 12.0)


def vibrato_clip(f0: float, rate: float, depth_cents: float) -> np.ndarray:
    """Sawtooth with every harmonic below Nyquist and a sinusoidal vibrato of +-depth_cents."""
    t = np.arange(int(SECONDS * SR)) / SR
    path = f0 * 2.0 ** (depth_cents / 1200.0 * np.sin(2.0 * np.pi * rate * t))
    clip = bandlimited_frequency_path(path, sample_rate=SR, waveform="sawtooth")
    return (0.5 * clip / np.abs(clip).max()).astype(np.float32)


def fit_vibrato(pitch_hz: np.ndarray, f0: float, rate: float, depth_cents: float) -> dict:
    """Least-squares sine at the known rate, on the frames away from the ends."""
    t = np.arange(len(pitch_hz)) * (HOP / SR)
    use = (t >= EDGE) & (t <= SECONDS - EDGE) & (pitch_hz > 0)
    cents = 1200.0 * np.log2(pitch_hz[use] / f0)
    angle = 2.0 * np.pi * rate * t[use]
    basis = np.column_stack([np.sin(angle), np.cos(angle), np.ones(use.sum())])
    (a, b, mean), *_ = np.linalg.lstsq(basis, cents, rcond=None)
    return {
        "kept": float(np.hypot(a, b) / depth_cents),
        "delay_ms": float(-np.arctan2(b, a) / (2.0 * np.pi * rate) * 1000.0),
        "offset_cents": float(mean),
        "rest_cents": float(np.sqrt(np.mean((cents - basis @ (a, b, mean)) ** 2))),
    }


def evaluate(models: list[str], depth_cents: float) -> list[dict]:
    rows = []
    for name in models:
        tracker = HSPE.from_pretrained(name)
        for rate in RATES_HZ:
            for f0 in PITCHES_HZ:
                result = tracker.detect(vibrato_clip(f0, rate, depth_cents), sample_rate=SR)
                rows.append({"model": name, "rate_hz": rate, "f0_hz": f0, "depth_cents": depth_cents,
                             **fit_vibrato(result.pitch_hz, f0, rate, depth_cents)})
    return rows


def table(rows: list[dict]) -> str:
    lines = ["| Model | Rate | Kept | Delay | Rest |", "|---|---|---|---|---|"]
    for name in dict.fromkeys(row["model"] for row in rows):
        for rate in RATES_HZ:
            group = [row for row in rows if row["model"] == name and row["rate_hz"] == rate]
            kept = [row["kept"] for row in group]
            delay = [row["delay_ms"] for row in group]
            rest = max(row["rest_cents"] for row in group)
            lines.append(f"| {name} | {rate:g} Hz | {min(kept):.3f} to {max(kept):.3f} "
                         f"| {min(delay):+.2f} to {max(delay):+.2f} ms | {rest:.1f} cents |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["offline", "fast"], help="variants or .onnx paths")
    parser.add_argument("--depth", type=float, default=50.0, help="vibrato depth in cents, each way")
    parser.add_argument("--out", type=Path, help="write every measurement to this JSON file")
    args = parser.parse_args()
    measurements = evaluate(args.models, args.depth)
    print(table(measurements))
    if args.out:
        args.out.write_text(json.dumps(measurements, indent=2) + "\n")
