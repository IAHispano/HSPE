"""Singing regression benchmark on MIR-1K (1,000 clips, 19 singers).

MIR-1K singing vocals (right channel) and human-labeled pitch contours (PitchLabel/*.pv)
are excluded from HSPE training and confidence calibration. Some clips informed v1.1 development.

Evaluates trackers at fixed thresholds across four singing conditions:
  - clean:      isolated vocal channel (ch1)
  - mix_+10dB:  vocal + karaoke accompaniment (ch0) scaled to +10 dB SNR
  - mix_+5dB:   vocal + karaoke accompaniment scaled to +5 dB SNR
  - mix_0dB:    vocal + karaoke accompaniment scaled to 0 dB SNR
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
FMIN = 50.0
FMAX = 1100.0
CONDITIONS = ("clean", "mix_+10dB", "mix_+5dB", "mix_0dB")
CONDITION_SNR = {"clean": None, "mix_+10dB": 10.0, "mix_+5dB": 5.0, "mix_0dB": 0.0}

_WORKER_TRACKERS: dict[str, Any] = {}


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _mix_condition(vocal: np.ndarray, music: np.ndarray, snr_db: float | None) -> np.ndarray:
    v = vocal.astype(np.float32, copy=False)
    if snr_db is None:
        peak = float(np.max(np.abs(v)))
        return (v / peak * 0.9).astype(np.float32) if peak > 1e-8 else v
    v_rms = _rms(v)
    m_rms = _rms(music)
    if v_rms < 1e-8 or m_rms < 1e-8:
        mix = v.copy()
    else:
        scale = (v_rms / m_rms) * (10.0 ** (-snr_db / 20.0))
        mix = v + music.astype(np.float32, copy=False) * np.float32(scale)
    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix = mix * np.float32(0.95 / peak)
    return mix.astype(np.float32, copy=False)


def _align_to_grid(
    t_pred: np.ndarray,
    p_pred: np.ndarray,
    c_pred: np.ndarray,
    t_gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor alignment with edge extension for this evaluation."""
    if len(t_pred) == 0:
        z = np.zeros(len(t_gt), dtype=np.float64)
        return z, z
    idx = np.searchsorted(t_pred, t_gt)
    idx_hi = np.clip(idx, 0, len(t_pred) - 1)
    idx_lo = np.clip(idx - 1, 0, len(t_pred) - 1)
    choose_lo = np.abs(t_gt - t_pred[idx_lo]) <= np.abs(t_gt - t_pred[idx_hi])
    best = np.where(choose_lo, idx_lo, idx_hi)
    return np.asarray(p_pred[best], dtype=np.float64), np.asarray(c_pred[best], dtype=np.float64)


def _init_worker(specs: list[dict[str, Any]], project_root: str, use_cuda: bool = False) -> None:
    global _WORKER_TRACKERS
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if not use_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    pb_dir = str(Path(project_root) / "pitch-benchmark")
    if pb_dir not in sys.path:
        sys.path.insert(0, pb_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    hspe_needed = any(s["kind"] == "hspe" for s in specs)
    if hspe_needed:
        from hspe.predictor import HSPE

    pb_needed = any(s["kind"] == "pb" for s in specs)
    if pb_needed:
        from algorithms import build_algorithm, get_algorithm

    hspe_cache: dict[str, Any] = {}
    _WORKER_TRACKERS = {}
    for spec in specs:
        name = spec["name"]
        kind = spec["kind"]
        if kind == "hspe":
            mp = str(spec["model_path"])
            if mp not in hspe_cache:
                hspe_cache[mp] = HSPE(mp, device="cpu", threads=1)
            _WORKER_TRACKERS[name] = ("hspe", mp, hspe_cache[mp], float(spec["threshold"]))
        elif kind == "pb":
            cls = get_algorithm(spec["algo"])
            if cls is None:
                raise RuntimeError(f"pitch-benchmark algorithm {spec['algo']!r} unavailable")
            inst = build_algorithm(cls, SAMPLE_RATE, 160, FMIN, FMAX)
            if use_cuda:
                import torch

                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                if spec["algo"] == "RMVPE":
                    inst.model = inst.model.to("cuda")
                    _WORKER_TRACKERS[name] = ("pb_rmvpe_cuda", spec["algo"], inst, float(spec["threshold"]))
                elif spec["algo"] == "FCPE":
                    from torchfcpe import spawn_bundled_infer_model
                    import contextlib, io

                    with contextlib.redirect_stdout(io.StringIO()):
                        inst.model = spawn_bundled_infer_model(device="cuda")
                    inst.band = inst.band.to("cuda")
                    _WORKER_TRACKERS[name] = ("pb_fcpe_cuda", spec["algo"], inst, float(spec["threshold"]))
                elif spec["algo"] == "PESTO":
                    inst.model = inst.model.to("cuda")
                    inst.band = inst.band.to("cuda")
                    _WORKER_TRACKERS[name] = ("pb_pesto_cuda", spec["algo"], inst, float(spec["threshold"]))
                else:
                    _WORKER_TRACKERS[name] = ("pb", spec["algo"], inst, float(spec["threshold"]))
            else:
                _WORKER_TRACKERS[name] = ("pb", spec["algo"], inst, float(spec["threshold"]))
        else:
            raise ValueError(f"Unknown tracker kind: {kind!r}")


def _run_tracker(
    entry: tuple[str, str, Any, float],
    audio: np.ndarray,
    t_gt: np.ndarray,
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    kind, key, obj, thresh = entry
    if kind == "hspe":
        if key not in cache:
            res = obj.detect(audio, sample_rate=SAMPLE_RATE, fmin=FMIN, fmax=FMAX)
            cache[key] = _align_to_grid(res.timestamps, res.pitch_hz, res.confidence, t_gt)
        p, c = cache[key]
        voiced = (c >= thresh) & (p > 0)
        return p, voiced
    if kind == "pb_rmvpe_cuda":
        import torch
        from algorithms.base import salience_band_mask
        from algorithms.rmvpe import CENTS_MAPPING, MODEL_HOP_LENGTH, MODEL_SAMPLE_RATE, to_local_average_cents
        from resampling import frame_times

        with torch.inference_mode():
            salience = obj.model(torch.from_numpy(audio.astype(np.float32)).to("cuda")).squeeze(0).cpu().numpy()
        salience = np.where(salience_band_mask(CENTS_MAPPING, obj.fmin, obj.fmax), salience, 0.0)
        cents = to_local_average_cents(salience)
        f0 = np.where(cents != 0, 10.0 * 2.0 ** (cents / 1200.0), 0.0)
        periodicity = np.max(salience, axis=1)
        t_pred = frame_times(len(f0), MODEL_HOP_LENGTH, MODEL_SAMPLE_RATE)
        p, c = _align_to_grid(np.asarray(t_pred, dtype=np.float64), np.asarray(f0, dtype=np.float64), np.asarray(periodicity, dtype=np.float64), t_gt)
        p = np.clip(p, FMIN, FMAX) * (p > 0)
        return p, (c >= thresh) & (p > 0)
    if kind == "pb_fcpe_cuda":
        import torch
        from resampling import frame_times

        with torch.inference_mode():
            wav = torch.from_numpy(np.ascontiguousarray(audio.astype(np.float32)))[None, :, None].to("cuda")
            mel = obj.model.wav2mel(wav, obj.model_sample_rate)
            latent = obj.model.model(mel) * obj.band
            cents = obj.model.model.latent2cents_local_decoder(latent, mask=False)
            pitch = obj.model.model.cent_to_f0(cents)[0, :, 0].cpu().numpy()
            confidence = latent.amax(dim=-1)[0].cpu().numpy()
        t_pred = frame_times(len(pitch), obj.model_hop_size, obj.model_sample_rate)
        p, c = _align_to_grid(np.asarray(t_pred, dtype=np.float64), np.asarray(pitch, dtype=np.float64), np.asarray(confidence, dtype=np.float64), t_gt)
        p = np.clip(p, FMIN, FMAX) * (p > 0)
        return p, (c >= thresh) & (p > 0)
    if kind == "pb_pesto_cuda":
        import torch
        from pesto.utils import reduce_activations
        from algorithms.pesto import REDUCTION
        from resampling import frame_times

        with torch.inference_mode():
            _, confidence, _, activations = obj.model(
                torch.from_numpy(audio.astype(np.float32)).to("cuda"),
                sr=obj.sample_rate,
                convert_to_freq=False,
                return_activations=True,
            )
            semitones = reduce_activations(activations * obj.band, reduction=REDUCTION)
        pitch = 440.0 * 2.0 ** ((semitones.cpu().numpy() - 69.0) / 12.0)
        t_pred = frame_times(len(pitch), obj.hop_size, obj.sample_rate)
        p, c = _align_to_grid(np.asarray(t_pred, dtype=np.float64), np.asarray(pitch, dtype=np.float64), np.asarray(confidence.cpu().numpy(), dtype=np.float64), t_gt)
        p = np.clip(p, FMIN, FMAX) * (p > 0)
        return p, (c >= thresh) & (p > 0)
    # pitch-benchmark algorithm (CPU)
    t_pred, p_pred, c_pred = obj._extract_raw_pitch_and_periodicity(audio)
    p, c = _align_to_grid(np.asarray(t_pred, dtype=np.float64), np.asarray(p_pred, dtype=np.float64), np.asarray(c_pred, dtype=np.float64), t_gt)
    p = np.clip(p, FMIN, FMAX) * (p > 0)
    voiced = (c >= thresh) & (p > 0)
    return p, voiced


def _score_clip(args: tuple[str, str, str, list[str]]) -> list[dict[str, Any]]:
    clip_id, wav_path, pv_path, conditions = args
    singer = clip_id.split("_")[0]
    stereo, sr = sf.read(wav_path, dtype="float32")
    if sr != SAMPLE_RATE or stereo.ndim != 2 or stereo.shape[1] != 2:
        raise ValueError(f"Unexpected MIR-1K audio format for {clip_id}: shape={stereo.shape}, sr={sr}")
    music = stereo[:, 0]
    vocal = stereo[:, 1]

    midi = np.array([float(x) for x in Path(pv_path).read_text().split()], dtype=np.float64)
    gt_hz = np.where(midi > 0.0, 440.0 * (2.0 ** ((midi - 69.0) / 12.0)), 0.0)
    t_gt = 0.020 + np.arange(len(gt_hz), dtype=np.float64) * 0.020
    ref_v = gt_hz > 0.0
    n_ref = int(ref_v.sum())
    n_total = int(len(gt_hz))

    rows: list[dict[str, Any]] = []
    for cond in conditions:
        x = _mix_condition(vocal, music, CONDITION_SNR[cond])
        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, entry in _WORKER_TRACKERS.items():
            pred_hz, pred_v = _run_tracker(entry, x, t_gt, cache)
            tp = int(np.sum(ref_v & pred_v))
            fp = int(np.sum((~ref_v) & pred_v))
            fn = int(np.sum(ref_v & (~pred_v)))
            tn = int(np.sum((~ref_v) & (~pred_v)))

            # Jointly voiced pitch hits (for Pitch F1 and MIREX Overall Accuracy)
            both = ref_v & pred_v & (pred_hz > 0)
            if np.any(both):
                signed_v = 1200.0 * np.log2(pred_hz[both] / gt_hz[both])
                abs_v = np.abs(signed_v)
                voiced_hits_50 = int(np.sum(abs_v < 50.0))
                oct_err = int(np.sum((abs_v >= 1100.0) & (abs_v <= 1300.0)))
            else:
                voiced_hits_50 = oct_err = 0

            # Standard MIREX Raw Pitch / Chroma Accuracy over all voiced reference frames
            raw_eval = ref_v & (pred_hz > 0)
            if np.any(raw_eval):
                signed_r = 1200.0 * np.log2(pred_hz[raw_eval] / gt_hz[raw_eval])
                abs_r = np.abs(signed_r)
                raw_hits_10 = int(np.sum(abs_r < 10.0))
                raw_hits_25 = int(np.sum(abs_r < 25.0))
                raw_hits_50 = int(np.sum(abs_r < 50.0))
                chroma_r = np.abs(((signed_r + 600.0) % 1200.0) - 600.0)
                raw_hits_chroma_50 = int(np.sum(chroma_r < 50.0))
            else:
                raw_hits_10 = raw_hits_25 = raw_hits_50 = raw_hits_chroma_50 = 0

            # MIREX Overall Accuracy: correct voiced (<50c) + true unvoiced / total frames
            oa_hits = voiced_hits_50 + tn
            rows.append(
                {
                    "model": name,
                    "condition": cond,
                    "clip": clip_id,
                    "singer": singer,
                    "n_frames": n_total,
                    "n_ref": n_ref,
                    "n_pred": tp + fp,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "voiced_hits_50": voiced_hits_50,
                    "raw_hits_10": raw_hits_10,
                    "raw_hits_25": raw_hits_25,
                    "raw_hits_50": raw_hits_50,
                    "raw_hits_chroma_50": raw_hits_chroma_50,
                    "oct_err": oct_err,
                    "oa_hits": oa_hits,
                }
            )
    return rows


def _metrics_from_sums(s: dict[str, float]) -> dict[str, float]:
    denom_f1 = s["n_ref"] + s["n_pred"]
    pitch_f1 = (2.0 * s["voiced_hits_50"] / denom_f1) if denom_f1 > 0 else 0.0
    voicing_f1 = (2.0 * s["tp"] / denom_f1) if denom_f1 > 0 else 0.0
    rpa50 = (s["raw_hits_50"] / s["n_ref"]) if s["n_ref"] > 0 else 0.0
    rpa25 = (s["raw_hits_25"] / s["n_ref"]) if s["n_ref"] > 0 else 0.0
    rpa10 = (s["raw_hits_10"] / s["n_ref"]) if s["n_ref"] > 0 else 0.0
    rca = (s["raw_hits_chroma_50"] / s["n_ref"]) if s["n_ref"] > 0 else 0.0
    oa = (s["oa_hits"] / s["n_frames"]) if s["n_frames"] > 0 else 0.0
    oct_rate = (s["oct_err"] / s["tp"]) if s["tp"] > 0 else 0.0
    return {
        "pitch_f1_50c": pitch_f1,
        "voicing_f1": voicing_f1,
        "rpa_50c": rpa50,
        "rpa_25c": rpa25,
        "rpa_10c": rpa10,
        "rca_50c": rca,
        "overall_acc": oa,
        "octave_err_pct": oct_rate * 100.0,
    }


def _bootstrap_f1(clip_stats: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """clip_stats shape [N, 3] = (hits_50, n_ref, n_pred); picks shape [B, N]."""
    B, N = picks.shape
    flat = picks + (np.arange(B, dtype=np.int64) * N)[:, None]
    counts = np.bincount(flat.ravel(), minlength=B * N).reshape(B, N).astype(np.float64)
    sums = counts @ clip_stats
    denom = sums[:, 1] + sums[:, 2]
    return np.divide(2.0 * sums[:, 0], denom, out=np.zeros(B), where=denom > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mir1k", type=Path, default=Path("dataset/independent/MIR-1K"))
    parser.add_argument("--out", type=Path, default=Path("runs/independent_eval/mir1k"))
    parser.add_argument("--spec-json", type=Path, default=None, help="JSON list of tracker specs")
    parser.add_argument("--merge-csvs", nargs="+", type=Path, default=None, help="Merge existing clip CSVs without re-running inference")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cuda", action="store_true", help="Run PyTorch pitch-benchmark baselines (RMVPE/FCPE/PESTO) on CUDA")
    parser.add_argument("--limit", type=int, default=0, help="Limit clips for smoke testing (0 = all 1000)")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    if args.merge_csvs:
        int_cols = ("n_frames", "n_ref", "n_pred", "tp", "fp", "fn", "tn", "voiced_hits_50", "raw_hits_10", "raw_hits_25", "raw_hits_50", "raw_hits_chroma_50", "oct_err", "oa_hits")
        for csv_path in args.merge_csvs:
            with csv_path.open() as fh:
                for row in csv.DictReader(fh):
                    for k in int_cols:
                        row[k] = int(row[k])
                    all_rows.append(row)
        specs = [{"name": m} for m in dict.fromkeys(r["model"] for r in all_rows)]
        clip_order = sorted({r["clip"] for r in all_rows})
    else:
        if args.spec_json is None:
            parser.error("--spec-json is required unless --merge-csvs is given")
        specs = json.loads(args.spec_json.read_text())
        wavs = sorted((args.mir1k / "Wavfile").glob("*.wav"))
        if args.limit > 0:
            wavs = wavs[: args.limit]
        jobs = []
        for w in wavs:
            pv = args.mir1k / "PitchLabel" / (w.stem + ".pv")
            if not pv.is_file():
                raise FileNotFoundError(f"Missing PitchLabel for {w.name}: {pv}")
            jobs.append((w.stem, str(w), str(pv), list(args.conditions)))

        print(f"[MIR-1K] Evaluating {len(specs)} trackers on {len(jobs)} clips x {len(args.conditions)} conditions (cuda={args.cuda})...", flush=True)
        if args.workers <= 1:
            _init_worker(specs, str(project_root), use_cuda=args.cuda)
            for i, job in enumerate(jobs, 1):
                all_rows.extend(_score_clip(job))
                if i % 100 == 0 or i == len(jobs):
                    print(f"[MIR-1K] {i}/{len(jobs)} clips done", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(specs, str(project_root), args.cuda),
            ) as ex:
                for i, chunk in enumerate(ex.map(_score_clip, jobs, chunksize=8), 1):
                    all_rows.extend(chunk)
                    if i % 100 == 0 or i == len(jobs):
                        print(f"[MIR-1K] {i}/{len(jobs)} clips done", flush=True)
        clip_order = [j[0] for j in jobs]

    # Save raw clip-level CSV
    clips_csv = args.out / "mir1k_clips.csv"
    with clips_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Aggregate pooled metrics + paired clip bootstrap CIs
    clip_idx = {c: i for i, c in enumerate(clip_order)}
    n_clips = len(clip_order)
    rng = np.random.default_rng(20261227)
    picks = rng.integers(0, n_clips, size=(args.n_boot, n_clips))

    summary_rows: list[dict[str, Any]] = []
    boot_reps: dict[tuple[str, str], np.ndarray] = {}
    model_names = [s["name"] for s in specs]

    n_singers = len({r["singer"] for r in all_rows})
    for cond in args.conditions:
        for name in model_names:
            sub = [r for r in all_rows if r["model"] == name and r["condition"] == cond]
            sums = {
                k: float(sum(r[k] for r in sub))
                for k in ("n_frames", "n_ref", "n_pred", "tp", "fp", "fn", "tn", "voiced_hits_50", "raw_hits_10", "raw_hits_25", "raw_hits_50", "raw_hits_chroma_50", "oct_err", "oa_hits")
            }
            m = _metrics_from_sums(sums)
            arr = np.zeros((n_clips, 3), dtype=np.float64)
            for r in sub:
                arr[clip_idx[r["clip"]]] = (r["voiced_hits_50"], r["n_ref"], r["n_pred"])
            reps = _bootstrap_f1(arr, picks)
            boot_reps[(name, cond)] = reps
            lo, hi = np.percentile(reps, [2.5, 97.5])
            summary_rows.append(
                {
                    "model": name,
                    "condition": cond,
                    "clips": n_clips,
                    "pitch_f1_50c": m["pitch_f1_50c"],
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "voicing_f1": m["voicing_f1"],
                    "rpa_50c": m["rpa_50c"],
                    "rpa_25c": m["rpa_25c"],
                    "rpa_10c": m["rpa_10c"],
                    "rca_50c": m["rca_50c"],
                    "overall_acc": m["overall_acc"],
                    "octave_err_pct": m["octave_err_pct"],
                }
            )

    # Also compute mean across all evaluated conditions per model
    macro_rows: list[dict[str, Any]] = []
    for name in model_names:
        cond_reps = [boot_reps[(name, c)] for c in args.conditions]
        mean_rep = np.mean(cond_reps, axis=0)
        lo, hi = np.percentile(mean_rep, [2.5, 97.5])
        sub = [r for r in summary_rows if r["model"] == name]
        macro_rows.append(
            {
                "model": name,
                "conditions": len(args.conditions),
                "mean_pitch_f1_50c": float(np.mean([r["pitch_f1_50c"] for r in sub])),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "mean_voicing_f1": float(np.mean([r["voicing_f1"] for r in sub])),
                "mean_rpa_50c": float(np.mean([r["rpa_50c"] for r in sub])),
                "mean_rpa_10c": float(np.mean([r["rpa_10c"] for r in sub])),
                "mean_overall_acc": float(np.mean([r["overall_acc"] for r in sub])),
                "mean_octave_err_pct": float(np.mean([r["octave_err_pct"] for r in sub])),
            }
        )

    with (args.out / "mir1k_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (args.out / "mir1k_macro.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(macro_rows[0].keys()))
        w.writeheader()
        w.writerows(macro_rows)

    # Paired bootstrap contrasts vs first tracker (HSPE-Offline)
    primary = model_names[0]
    contrasts = []
    for cond in args.conditions:
        for other in model_names[1:]:
            diff = boot_reps[(primary, cond)] - boot_reps[(other, cond)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p_val = [r["pitch_f1_50c"] for r in summary_rows if r["model"] == primary and r["condition"] == cond][0]
            o_val = [r["pitch_f1_50c"] for r in summary_rows if r["model"] == other and r["condition"] == cond][0]
            contrasts.append(
                {
                    "condition": cond,
                    "first": primary,
                    "second": other,
                    "delta_f1": p_val - o_val,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "excludes_zero": bool(lo > 0 or hi < 0),
                }
            )

    payload = {
        "dataset": "MIR-1K",
        "clips": n_clips,
        "singers": n_singers,
        "conditions": list(args.conditions),
        "n_boot": args.n_boot,
        "specs": specs,
        "macro": macro_rows,
        "by_condition": summary_rows,
        "contrasts": contrasts,
    }
    (args.out / "mir1k_results.json").write_text(json.dumps(payload, indent=2) + "\n")

    # Render clean Markdown summary
    md = [f"# MIR-1K Singing Evaluation ({n_clips} clips, {n_singers} singers)\n"]
    md.append(
        "> **Scope:** HSPE excludes MIR-1K vocals from training and calibration. The v1.1 stress test used a subset of these recordings during development. "
        "Note that RMVPE and PESTO (`mir-1k_g7`) were originally trained on MIR-1K; their scores here reflect in-domain training exposure.\n"
    )
    md.append("## Macro Average Across Conditions\n")
    md.append("| Model | Mean Pitch F1@50c ↑ [95% CI] | Mean Voicing F1 ↑ | Mean RPA@50c ↑ | Mean RPA@10c ↑ | Mean OA ↑ | Octave Err % ↓ |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in sorted(macro_rows, key=lambda x: -x["mean_pitch_f1_50c"]):
        md.append(
            f"| {r['model']} | **{r['mean_pitch_f1_50c']:.4f}** [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | "
            f"{r['mean_voicing_f1']:.4f} | {r['mean_rpa_50c']:.4f} | {r['mean_rpa_10c']:.4f} | "
            f"{r['mean_overall_acc']:.4f} | {r['mean_octave_err_pct']:.2f}% |"
        )
    md.append("\n## Breakdown by Condition\n")
    md.append("| Condition | Model | Pitch F1@50c ↑ [95% CI] | Voicing F1 ↑ | RPA@50c ↑ | RPA@25c ↑ | RPA@10c ↑ | RCA@50c ↑ | OA ↑ | Oct % ↓ |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond in args.conditions:
        sub = sorted([r for r in summary_rows if r["condition"] == cond], key=lambda x: -x["pitch_f1_50c"])
        for r in sub:
            md.append(
                f"| {cond} | {r['model']} | {r['pitch_f1_50c']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | "
                f"{r['voicing_f1']:.4f} | {r['rpa_50c']:.4f} | {r['rpa_25c']:.4f} | {r['rpa_10c']:.4f} | "
                f"{r['rca_50c']:.4f} | {r['overall_acc']:.4f} | {r['octave_err_pct']:.2f}% |"
            )
    (args.out / "MIR1K_REPORT.md").write_text("\n".join(md) + "\n")
    print(f"[MIR-1K] Wrote {args.out / 'MIR1K_REPORT.md'} and {args.out / 'mir1k_results.json'}", flush=True)


if __name__ == "__main__":
    main()
