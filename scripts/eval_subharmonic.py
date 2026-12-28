"""Reusable Subharmonic Stress Benchmark (Period-2 & Period-3 vocal roughness)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hspe.predictor import HSPEPredictor

SR = 16000
HOP = 160


def apply_subharmonic(
    audio: np.ndarray,
    f0_hz: np.ndarray,
    period_mult: int = 3,
    depth: float = 0.20,
    second_harmonic_ratio: float = 0.0,
) -> np.ndarray:
    """Apply phase-locked period-k vocal roughness / subharmonic AM modulation."""
    n = len(audio)
    t_frames = np.arange(len(f0_hz), dtype=np.float64) * (HOP / SR)
    t_samples = np.arange(n, dtype=np.float64) / SR
    f0_s = np.interp(t_samples, t_frames, np.nan_to_num(f0_hz, nan=0.0))
    voiced = f0_s > 30.0
    dphi = 2.0 * np.pi * (f0_s / float(period_mult)) / SR
    phi = np.cumsum(dphi)
    mod_term = depth * np.cos(phi)
    if second_harmonic_ratio > 0.0:
        mod_term = mod_term + (depth * second_harmonic_ratio) * np.cos(2.0 * phi)
    mod = np.where(voiced, 1.0 + mod_term, 1.0).astype(np.float32)
    y = audio * mod
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def eval_metrics(pred_hz: np.ndarray, gt_hz: np.ndarray, f0_min: float = 30.0) -> dict:
    L = min(len(pred_hz), len(gt_hz))
    p = pred_hz[:L]
    g = gt_hz[:L]
    v = np.isfinite(g) & (g >= f0_min)
    if not np.any(v):
        return {"n": 0, "rpa": 0.0, "s2": 0.0, "s3": 0.0, "unv": 0.0}
    pv, gv = p[v], g[v]
    vp = pv > 0.0
    c = np.full_like(gv, np.nan, dtype=np.float64)
    c[vp] = 1200.0 * np.log2(pv[vp] / gv[vp])
    return {
        "n": int(v.sum()),
        "rpa": float((vp & (np.abs(c) <= 50.0)).mean()),
        "s2": float((vp & (np.abs(c + 1200.0) <= 100.0)).mean()),
        "s3": float((vp & (np.abs(c + 1902.0) <= 100.0)).mean()),
        "unv": float((~vp).mean()),
    }


def load_mir1k_subset(max_clips: int = 50):
    wav_dir = REPO / "dataset/independent/MIR-1K/Wavfile"
    pv_dir = REPO / "dataset/independent/MIR-1K/PitchLabel"
    clips = []
    # Systematic sample in filename order.
    wavs = sorted(wav_dir.glob("*.wav"))
    if len(wavs) != 1000:
        raise ValueError("Expected 1,000 MIR-1K recordings")
    step = max(1, len(wavs) // max_clips)
    for wav_path in wavs[::step][:max_clips]:
        pv_path = pv_dir / (wav_path.stem + ".pv")
        if not pv_path.exists():
            raise FileNotFoundError(pv_path)
        data, sr = sf.read(wav_path, dtype="float32")
        if sr != SR:
            raise ValueError(wav_path)
        voice = data[:, 1] if data.ndim == 2 else data
        midi = np.loadtxt(pv_path, dtype=np.float64)
        gt_20ms = np.where(midi > 0, 440.0 * (2.0 ** ((midi - 69.0) / 12.0)), 0.0)
        n_frames = len(voice) // HOP
        t10 = np.arange(n_frames) * 0.010
        idx = np.clip(np.round((t10 - 0.010) / 0.020).astype(int), 0, len(gt_20ms) - 1)
        clips.append((wav_path.stem, voice.astype(np.float32), gt_20ms[idx]))
    return clips


def run_eval(models: dict, clips: list):
    conditions = [
        ("clean", 1, 0.0, 0.0, 30.0),
        ("p2_m0.15 (-22dB)", 2, 0.15, 0.0, 30.0),
        ("p2_m0.25 (-18dB)", 2, 0.25, 0.0, 30.0),
        ("p3_m0.20 (-20dB)", 3, 0.20, 0.0, 30.0),
        ("p3_m0.30 (-16dB)", 3, 0.30, 0.5, 30.0),
        ("p3_hiF0 (f0>=320)", 3, 0.25, 0.5, 320.0),
    ]
    results = {}
    for mname, fn in models.items():
        print(f"\n=== {mname} (50 MIR-1K vocals) ===")
        print(f"{'Condition':20s} | {'RPA@50c':>8s} | {'f0/2 %':>7s} | {'f0/3 %':>7s} | {'Unv %':>7s}")
        print("-" * 62)
        results[mname] = {}
        for cname, k, depth, r2, f0min in conditions:
            tot_n = 0
            tot_rpa = tot_s2 = tot_s3 = tot_unv = 0.0
            for _, audio, gt in clips:
                x = audio if depth == 0.0 else apply_subharmonic(audio, gt, k, depth, r2)
                f0 = fn(x)
                m = eval_metrics(f0, gt, f0_min=f0min)
                if m["n"] == 0:
                    continue
                tot_n += m["n"]
                tot_rpa += m["rpa"] * m["n"]
                tot_s2 += m["s2"] * m["n"]
                tot_s3 += m["s3"] * m["n"]
                tot_unv += m["unv"] * m["n"]
            r = {
                "frames": tot_n,
                "rpa": 100 * tot_rpa / max(1, tot_n),
                "s2": 100 * tot_s2 / max(1, tot_n),
                "s3": 100 * tot_s3 / max(1, tot_n),
                "unv": 100 * tot_unv / max(1, tot_n),
            }
            results[mname][cname] = r
            print(f"{cname:20s} | {r['rpa']:7.2f}% | {r['s2']:6.2f}% | {r['s3']:6.2f}% | {r['unv']:6.2f}%")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", type=Path, required=True)
    ap.add_argument("--fast", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    clips = load_mir1k_subset()
    models = {}
    for name, path in [("HSPE", args.offline), ("HSPE-Fast", args.fast)]:
        predictor = HSPEPredictor(str(path), threads=1)
        models[name] = lambda x, p=predictor: p.detect(x, sample_rate=SR).voiced_pitch(0.5)
    results = run_eval(models, clips)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
