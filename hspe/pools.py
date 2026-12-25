"""Degradation audio & room impulse response (RIR) pools loader."""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import soundfile as sf


class Pool:
    def __init__(self, entry: dict, pools_root: str):
        self.name = entry["name"]
        self.kind = entry.get("kind", "")
        self.point = bool(entry.get("point", False))
        self.label_safe = bool(entry.get("label_safe", False))
        self.dir = os.path.join(pools_root, entry["name"])
        self.path = os.path.join(self.dir, "pool.flac")
        self.index = {}
        self.offsets = np.zeros(1, dtype=np.int64)
        if self.kind == "colored":
            return
        with open(os.path.join(self.dir, "index.json")) as fh:
            self.index = json.load(fh)
        self.offsets = np.asarray(self.index["offsets"], dtype=np.int64)
        frames = sf.info(self.path).frames
        if int(self.offsets[-1]) != frames:
            raise RuntimeError(
                f"{self.name}: index.json ends at {int(self.offsets[-1])} but pool.flac has {frames}"
            )

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def _read(self, i: int, start: int, frames: int) -> np.ndarray:
        lo, hi = int(self.offsets[i]), int(self.offsets[i + 1])
        audio, _ = sf.read(
            self.path,
            start=lo + int(start),
            frames=int(frames),
            dtype="float32",
        )
        return audio

    def draw_window(self, n: int, rng: np.random.Generator) -> np.ndarray:
        i = int(rng.integers(len(self)))
        m = int(self.offsets[i + 1] - self.offsets[i])
        if m >= n:
            s = int(rng.integers(0, m - n + 1))
            return self._read(i, s, n)
        x = self._read(i, 0, m)
        reps = (n + m - 1) // m
        return np.tile(x, reps)[:n]


class RoomPool(Pool):
    def __init__(self, entry: dict, pools_root: str):
        super().__init__(entry, pools_root)
        self.p = self.index["p"]

    def draw(self, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        i = int(rng.integers(len(self)))
        return self._read(i, 0, int(self.offsets[i + 1] - self.offsets[i])), int(self.p[i])


def load_pools(pools_root: str) -> Tuple[List[Pool], List[RoomPool]]:
    with open(os.path.join(pools_root, "pools.json")) as fh:
        declared = json.load(fh)
    return (
        [Pool(e, pools_root) for e in declared["pools"]],
        [RoomPool(e, pools_root) for e in declared["rooms"]],
    )
