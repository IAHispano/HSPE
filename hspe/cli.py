"""Command-line interface for HSPE pitch and voicing confidence extraction."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .predictor import FMAX, FMIN, HOP, HSPEPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hspe",
        description="HSPE: Harmonic-Spectral Pitch Estimation (100 Hz ONNX F0 & confidence extractor)",
    )
    parser.add_argument("audio", type=Path, help="Input audio file (wav, flac, ogg, etc.)")
    parser.add_argument(
        "--model",
        type=str,
        default="offline",
        help="Pretrained variant ('offline' or 'realtime', auto-downloaded from Hugging Face) or path to a local .onnx model (default: offline)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output file (.csv, .npy, .npz, or .json). Prints summary if omitted.",
    )
    parser.add_argument("--fmin", type=float, default=FMIN, help="Minimum search frequency in Hz")
    parser.add_argument("--fmax", type=float, default=FMAX, help="Maximum search frequency in Hz")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence cutoff in [0, 1] for voiced_f0_hz (default: 0.5)",
    )
    parser.add_argument(
        "--hop",
        type=int,
        default=HOP,
        help="Output hop size at 16 kHz in samples (default: 160 = 10 ms / 100 Hz)",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="ONNX Runtime provider")
    parser.add_argument("--threads", type=int, default=None, help="ONNX Runtime intra-op CPU threads")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    audio, sr = sf.read(str(args.audio), dtype="float32", always_2d=False)
    try:
        detector = HSPEPredictor(args.model, device=args.device, threads=args.threads)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    if args.hop == detector.hop:
        res = detector.detect(audio, sample_rate=sr, fmin=args.fmin, fmax=args.fmax)
        timestamps = res.timestamps
        pitch_hz = res.pitch_hz
        confidence = res.confidence
        voiced_f0 = res.voiced_pitch(args.threshold)
    else:
        voiced_f0, confidence = detector.predict(
            audio,
            sample_rate=sr,
            fmin=args.fmin,
            fmax=args.fmax,
            threshold=args.threshold,
            hop_size=args.hop,
        )
        pitch_hz = voiced_f0
        timestamps = np.arange(len(voiced_f0), dtype=np.float64) * (args.hop / float(sr))

    voiced_mask = voiced_f0 > 0
    voiced_ratio = float(voiced_mask.mean()) if len(voiced_mask) else 0.0
    median_f0 = float(np.median(voiced_f0[voiced_mask])) if np.any(voiced_mask) else 0.0

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        suffix = args.out.suffix.lower()
        if suffix == ".csv":
            with args.out.open("w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["time_s", "pitch_hz", "voiced_f0_hz", "confidence"])
                for t, p, vf, c in zip(timestamps, pitch_hz, voiced_f0, confidence):
                    writer.writerow([f"{t:.4f}", f"{p:.4f}", f"{vf:.4f}", f"{c:.6f}"])
        elif suffix == ".npy":
            np.save(args.out, voiced_f0.astype(np.float32))
        elif suffix == ".npz":
            np.savez(
                args.out,
                timestamps=timestamps,
                pitch_hz=pitch_hz,
                voiced_f0_hz=voiced_f0,
                confidence=confidence,
                threshold=np.asarray(args.threshold, dtype=np.float32),
            )
        elif suffix == ".json":
            payload = {
                "audio": str(args.audio),
                "model": str(args.model),
                "sample_rate": int(sr),
                "frames": int(len(timestamps)),
                "threshold": float(args.threshold),
                "voiced_fraction": voiced_ratio,
                "median_voiced_f0_hz": median_f0,
                "timestamps": [round(float(x), 4) for x in timestamps],
                "pitch_hz": [round(float(x), 4) for x in pitch_hz],
                "voiced_f0_hz": [round(float(x), 4) for x in voiced_f0],
                "confidence": [round(float(x), 6) for x in confidence],
            }
            args.out.write_text(json.dumps(payload, indent=2) + "\n")
        else:
            parser.error(f"Unsupported output extension {suffix!r}; choose .csv, .npy, .npz, or .json")

    print(
        f"[HSPE] {args.audio.name}: frames={len(timestamps)} "
        f"voiced={voiced_ratio*100:.1f}% median_f0={median_f0:.2f} Hz"
        + (f" -> {args.out}" if args.out else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
