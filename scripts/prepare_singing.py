"""Curate clean, strictly leak-free real singing corpora (VocalSet + GTSinger) at 16 kHz / 10 ms.

Zero overlap with held-out evaluation corpora (KEELE, FDA, APLAWD, AVID, OSFGlottis, SVD,
SpeechSynth, Vocadito, URMP, Bach10Synth).

Storage discipline:
  - Streams/converts audio directly to 16 kHz mono FLAC (~10 MB/hour).
  - Deletes downloaded temporary archives/WAVs immediately after conversion.
  - Runs 4-estimator + waveform-periodicity consensus labeling natively at 10 ms (hop=160).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from consensus_labeler import (  # noqa: E402
    HOP_SIZE,
    SAMPLE_RATE,
    RMVPEHelper,
    build_consensus_10ms,
    predict_harvest_stonemask,
    predict_praat,
    resample_contour_to_grid,
)

VOCALSET_URL = "https://zenodo.org/records/1442513/files/VocalSet11.zip?download=1"

# Global worker cache for SwiftF0 in multiprocessing pool
_WORKER_SWIFT = None


def _init_worker():
    global _WORKER_SWIFT
    os.environ["OMP_NUM_THREADS"] = "1"
    from swift_f0 import SwiftF0

    _WORKER_SWIFT = SwiftF0(threads=1, spin=False)


def _cpu_trackers_one(args: Tuple[str, np.ndarray, np.ndarray]):
    """Run SwiftF0 + Praat + WORLD Harvest/StoneMask + Consensus on one clip."""
    flac_path, rmvpe_f0, _rmvpe_conf = args
    audio, sr = sf.read(flac_path, dtype="float32")
    assert sr == SAMPLE_RATE
    n_frames = len(rmvpe_f0)
    target_times = np.arange(n_frames, dtype=np.float64) * (HOP_SIZE / float(SAMPLE_RATE))

    res = _WORKER_SWIFT.detect(audio, SAMPLE_RATE, fmin=46.875, fmax=2093.75)
    swift_f0, swift_conf = resample_contour_to_grid(
        res.pitch_hz, res.confidence, res.timestamps, target_times
    )
    praat_f0 = predict_praat(audio, target_times)
    harvest_f0 = predict_harvest_stonemask(audio, n_frames)

    pitch, trusted, stats = build_consensus_10ms(
        audio, rmvpe_f0, swift_f0, swift_conf, praat_f0, harvest_f0, tol_cents=25.0
    )
    return flac_path, pitch, trusted, stats


def _to_16k_mono_float32(data: np.ndarray, sr: int) -> np.ndarray:
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32)
    if sr != SAMPLE_RATE:
        data = soxr.resample(data, sr, SAMPLE_RATE, quality="HQ").astype(np.float32)
    # Remove DC offset & guard clipping without destroying dynamics
    data = data - float(np.mean(data))
    peak = float(np.max(np.abs(data)))
    if peak > 0.99:
        data = data * (0.98 / peak)
    return np.ascontiguousarray(data, dtype=np.float32)


def label_corpus_dir(corpus_dir: Path, workers: int = 8) -> dict:
    """Run GPU RMVPE pass followed by parallel CPU consensus labeling for all FLACs in corpus_dir."""
    audio_dir = corpus_dir / "audio"
    label_dir = corpus_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    flacs = sorted(audio_dir.glob("*.flac"))
    pending = [p for p in flacs if not (label_dir / f"{p.stem}.npz").exists()]
    if not pending:
        print(f"[{corpus_dir.name}] All {len(flacs)} clips already labeled.", flush=True)
        return {"clips": len(flacs), "newly_labeled": 0}

    print(f"[{corpus_dir.name}] Labeling {len(pending)} clips in checkpointed chunks of 400...", flush=True)
    rmvpe = RMVPEHelper(device="cuda")
    trusted_fracs, voiced_fracs = [], []
    newly_labeled = 0
    chunk_sz = 400
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for start in range(0, len(pending), chunk_sz):
            batch_paths = pending[start : start + chunk_sz]
            tasks = []
            for p in batch_paths:
                audio, sr = sf.read(str(p), dtype="float32")
                n_frames = len(audio) // HOP_SIZE
                if n_frames < 5:
                    continue
                f0_r, conf_r = rmvpe.predict(audio, n_frames)
                tasks.append((str(p), f0_r, conf_r))
            for flac_path, pitch, trusted, stats in tqdm(
                pool.map(_cpu_trackers_one, tasks, chunksize=8),
                total=len(tasks),
                desc=f"{corpus_dir.name} [{start+len(batch_paths)}/{len(pending)}]",
            ):
                stem = Path(flac_path).stem
                np.savez_compressed(
                    label_dir / f"{stem}.npz",
                    pitch=pitch.astype(np.float32),
                    trusted=trusted.astype(bool),
                    hop_size=np.int32(HOP_SIZE),
                )
                trusted_fracs.append(stats["trusted_frac"])
                voiced_fracs.append(stats["voiced_trusted_frac"])
                newly_labeled += 1
    del rmvpe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "corpus": corpus_dir.name,
        "clips": len(flacs),
        "newly_labeled": newly_labeled,
        "mean_trusted_frac": round(float(np.mean(trusted_fracs)), 4) if trusted_fracs else 0.0,
        "mean_voiced_trusted_frac": round(float(np.mean(voiced_fracs)), 4) if voiced_fracs else 0.0,
        "hop_size": HOP_SIZE,
    }
    (corpus_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{corpus_dir.name}] Done: {summary}", flush=True)
    return summary


def prepare_vocalset(out_root: Path, workers: int = 8) -> dict:
    """Download VocalSet11.zip (~2.1 GB), extract WAV -> 16 kHz mono FLAC, delete zip, label."""
    corpus_dir = out_root / "VocalSet"
    audio_dir = corpus_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_path = corpus_dir / "manifest.json"

    if not meta_path.exists():
        zip_path = out_root / "_tmp_VocalSet11.zip"
        print(f"[VocalSet] Downloading {VOCALSET_URL}...", flush=True)
        urllib.request.urlretrieve(VOCALSET_URL, zip_path)
        print("[VocalSet] Converting WAVs to 16 kHz mono FLAC...", flush=True)
        manifest = []
        idx = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            wav_names = sorted(
                n for n in zf.namelist()
                if n.lower().endswith(".wav") and "__MACOSX" not in n and not Path(n).name.startswith(".")
            )
            for name in tqdm(wav_names, desc="VocalSet -> FLAC"):
                try:
                    raw = zf.read(name)
                    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
                    wav16 = _to_16k_mono_float32(data, sr)
                    if len(wav16) < int(0.8 * SAMPLE_RATE):
                        continue
                    out_flac = audio_dir / f"{idx:07d}.flac"
                    sf.write(str(out_flac), wav16, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                    manifest.append({"id": idx, "src": name, "seconds": round(len(wav16) / SAMPLE_RATE, 3)})
                    idx += 1
                except Exception as e:
                    print(f"[VocalSet] Skipping {name}: {e}", flush=True)
        zip_path.unlink(missing_ok=True)
        meta_path.write_text(json.dumps(manifest, indent=2) + "\n")
        total_h = sum(m["seconds"] for m in manifest) / 3600.0
        print(f"[VocalSet] Converted {len(manifest)} clips ({total_h:.2f} hours).", flush=True)

    return label_corpus_dir(corpus_dir, workers=workers)


def prepare_gtsinger(
    out_root: Path,
    max_clips_per_singer: int = 160,
    workers: int = 8,
    seed: int = 42,
) -> dict:
    """Stream a balanced multi-language, multi-register, multi-technique subset of GTSinger.

    Balances across all 20 singers (Soprano, Alto, Tenor, Bass across 9 languages) and
    all 6 techniques (Breathy, Falsetto/Mixed, Vibrato, Glissando, Pharyngeal, Control).
    Deletes raw downloaded 48 kHz WAVs immediately after 16 kHz FLAC conversion.
    """
    corpus_dir = out_root / "GTSinger"
    audio_dir = corpus_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_path = corpus_dir / "manifest.json"

    if not meta_path.exists():
        api = HfApi()
        rng = np.random.default_rng(seed)
        langs = ["English", "Spanish", "Japanese", "Chinese", "Korean", "Italian", "German", "French", "Russian"]

        print("[GTSinger] Enumerating singers and technique WAV files on Hugging Face...", flush=True)
        selected_files: List[str] = []
        for lang in langs:
            singers = [x.path for x in api.list_repo_tree("GTSinger/GTSinger", path_in_repo=lang, repo_type="dataset")]
            for singer in singers:
                # Recursively list WAVs under this singer
                wavs = [
                    x.path
                    for x in api.list_repo_tree(
                        "GTSinger/GTSinger", path_in_repo=singer, repo_type="dataset", recursive=True
                    )
                    if x.path.endswith(".wav") and "Paired_Speech" not in x.path
                ]
                if not wavs:
                    continue
                # Group by technique directory so every technique is evenly represented
                by_tech: dict[str, list[str]] = {}
                for w in wavs:
                    parts = w.split("/")
                    tech = parts[2] if len(parts) > 2 else "other"
                    by_tech.setdefault(tech, []).append(w)

                per_tech = max(1, max_clips_per_singer // max(1, len(by_tech)))
                chosen = []
                for tech, files in sorted(by_tech.items()):
                    files_sorted = sorted(files)
                    if len(files_sorted) <= per_tech:
                        chosen.extend(files_sorted)
                    else:
                        picks = rng.choice(len(files_sorted), size=per_tech, replace=False)
                        chosen.extend(files_sorted[i] for i in sorted(picks))
                selected_files.extend(chosen)
                print(f"  {singer:25s}: selected {len(chosen):3d} / {len(wavs):4d} WAVs across {len(by_tech)} techniques", flush=True)

        print(f"[GTSinger] Downloading & converting {len(selected_files)} clips (12 threads) -> 16 kHz mono FLAC...", flush=True)
        from concurrent.futures import ThreadPoolExecutor

        manifest = []
        with tempfile.TemporaryDirectory(prefix="gtsinger_dl_", dir=str(out_root)) as tmp_dir:
            def _dl_and_convert(item):
                slot_id, remote_path = item
                try:
                    local_wav = hf_hub_download(
                        repo_id="GTSinger/GTSinger",
                        filename=remote_path,
                        repo_type="dataset",
                        local_dir=tmp_dir,
                    )
                    data, sr = sf.read(local_wav, dtype="float32")
                    Path(local_wav).unlink(missing_ok=True)
                    wav16 = _to_16k_mono_float32(data, sr)
                    if len(wav16) < int(1.0 * SAMPLE_RATE):
                        return None
                    if len(wav16) > int(25.0 * SAMPLE_RATE):
                        wav16 = wav16[: int(25.0 * SAMPLE_RATE)]
                    out_flac = audio_dir / f"{slot_id:07d}.flac"
                    sf.write(str(out_flac), wav16, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                    return {"id": slot_id, "src": remote_path, "seconds": round(len(wav16) / SAMPLE_RATE, 3)}
                except Exception as e:
                    print(f"[GTSinger] Skipping {remote_path}: {e}", flush=True)
                    return None

            with ThreadPoolExecutor(max_workers=12) as dl_pool:
                for rec in tqdm(
                    dl_pool.map(_dl_and_convert, enumerate(selected_files)),
                    total=len(selected_files),
                    desc="GTSinger -> FLAC",
                ):
                    if rec is not None:
                        manifest.append(rec)
            shutil.rmtree(tmp_dir, ignore_errors=True)

        meta_path.write_text(json.dumps(manifest, indent=2) + "\n")
        total_h = sum(m["seconds"] for m in manifest) / 3600.0
        print(f"[GTSinger] Converted {len(manifest)} clips ({total_h:.2f} hours).", flush=True)

    return label_corpus_dir(corpus_dir, workers=workers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("dataset/train"))
    parser.add_argument("--corpora", nargs="+", default=["vocalset", "gtsinger"])
    parser.add_argument("--gtsinger-per-singer", type=int, default=160)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    results = {}
    if "vocalset" in args.corpora:
        results["VocalSet"] = prepare_vocalset(args.out, workers=args.workers)
    if "gtsinger" in args.corpora:
        results["GTSinger"] = prepare_gtsinger(
            args.out, max_clips_per_singer=args.gtsinger_per_singer, workers=args.workers
        )
    print("\n=== Singing Curation Complete ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
