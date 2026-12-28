"""Measure Fast streaming against batch output on local audio files."""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from hspe import HSPE


def check(detector, paths):
    frames = changed = pitch_errors = voiced_errors = 0
    peak_gap = 0.
    times = []
    seconds = 0.
    for path in paths:
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        x = x[:, -1]  # MIR-1K stores isolated vocals on the right.
        ref = detector.detect(x, rate, 50., 2000.)
        stream = detector.stream(50., 2000.)
        parts = []
        start = 0
        for size in itertools.cycle((320, 457, 160, 1280, 913, 1600)):
            if start >= len(x):
                break
            before = perf_counter()
            parts.append(stream.push(x[start:start + size], rate))
            times.append(perf_counter() - before)
            start += size
        parts.append(stream.flush())
        seconds += len(x) / rate
        np.testing.assert_array_equal(np.concatenate([p.timestamps for p in parts]), ref.timestamps)
        hz = np.concatenate([p.pitch_hz for p in parts])
        conf = np.concatenate([p.confidence for p in parts])
        if not np.all(np.isfinite(hz)) or not np.all(np.isfinite(conf)):
            raise ValueError(f"Nonfinite result on {path}")
        frames += len(hz)
        voiced = conf >= .5
        target = ref.confidence >= .5
        changed += int((voiced != target).sum())
        errors = np.abs(1200 * np.log2(np.maximum(1, hz) / np.maximum(1, ref.pitch_hz))) > 50
        pitch_errors += int(errors.sum())
        voiced_errors += int((voiced & target & errors).sum())
        peak_gap = max(peak_gap, float(np.max(np.abs(conf - ref.confidence), initial=0)))
    if not frames:
        raise ValueError("No audio frames to evaluate")
    return dict(clips=len(paths), frames=frames, voiced_disagreements=changed,
                raw_pitch_differences_gt_50c=pitch_errors, voiced_pitch_differences_gt_50c=voiced_errors,
                max_confidence_gap=peak_gap, push_p95_ms=float(1000 * np.percentile(times, 95)),
                push_realtime_multiplier=seconds / sum(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    files = sorted(args.directory.glob("*.wav"))[::args.stride]
    stats = check(HSPE(args.model, threads=1), files)
    args.out.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
