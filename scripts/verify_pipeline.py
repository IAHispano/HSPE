"""Profile ONNX exports, check feature reversal and streaming parity, and audit corpus names."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hspe import HSPE
from hspe.export_onnx import export_model_to_onnx
from hspe.model import HSPENet
from hspe.train import make_preset_config

PRESETS = ["tcn_offline", "tcn_no_phase", "tcn_b48", "tcn_bigru", "tcn_bigru_sym", "tcn_wide", "tcn_realtime"]


def make_test_signal(seconds: float = 10.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    sig = np.sin(2 * np.pi * 440.0 * t) + 0.5 * np.sin(2 * np.pi * 880.0 * t) + 0.25 * np.sin(2 * np.pi * 1320.0 * t)
    return (sig / np.abs(sig).max()).astype(np.float32)


def benchmark_onnx_1core(onnx_path: Path, seconds: float = 10.0) -> float:
    """Measure exact 1-core CPU speed (x real-time) pinned to 1 thread."""
    audio = make_test_signal(seconds)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    feed = {
        "audio": audio[None],
        "fmin": np.array(65.0, dtype=np.float32),
        "fmax": np.array(1200.0, dtype=np.float32),
    }
    # Warmup
    sess.run(["pitch", "confidence"], feed)
    t0 = time.perf_counter()
    c0 = time.process_time()
    calls = 0
    while time.perf_counter() - t0 < 1.5:
        sess.run(["pitch", "confidence"], feed)
        calls += 1
    cpu = time.process_time() - c0
    return float((seconds * calls) / max(cpu, 1e-9))


def check_time_symmetry(model: HSPENet) -> float:
    """Reverse features directly to exclude waveform frame and padding effects."""
    model.eval()
    with torch.inference_mode():
        audio = torch.from_numpy(make_test_signal(2.0))[None]
        features, cues = model.frontend(audio)
        z, c, v = model.forward_features(features, cues)
        zr, cr, vr = model.forward_features(features.flip(-1), cues.flip(-1))
        return max(float((a - b.flip(1)).abs().max()) for a, b in ((z, zr), (c, cr), (v, vr)))


def check_streaming_equivalence(onnx_path: Path, causal: bool) -> float:
    """Verify HSPEStream matches offline/batch detect within float tolerance."""
    pred = HSPE(str(onnx_path), device="cpu", threads=1)
    audio = make_test_signal(seconds=3.0)
    batch = pred.detect(audio, 16000, 50.0, 2000.0)

    stream = pred.stream(50.0, 2000.0)
    chunk_samples = 1280  # 80 ms live streaming chunks
    parts_p, parts_c = [], []
    for i in range(0, len(audio), chunk_samples):
        r = stream.push(audio[i : i + chunk_samples], 16000)
        if len(r.pitch_hz):
            parts_p.append(r.pitch_hz)
            parts_c.append(r.confidence)
    r_end = stream.flush()
    if len(r_end.pitch_hz):
        parts_p.append(r_end.pitch_hz)
        parts_c.append(r_end.confidence)

    sp = np.concatenate(parts_p)
    sc = np.concatenate(parts_c)
    assert len(sp) == len(batch.pitch_hz), f"Stream len {len(sp)} != batch {len(batch.pitch_hz)}"
    np.testing.assert_allclose(sp, batch.pitch_hz, atol=1e-3, rtol=1e-5)
    np.testing.assert_allclose(sc, batch.confidence, atol=1e-5, rtol=1e-5)
    err_c = float(np.max(np.abs(sc - batch.confidence)))
    return err_c


def main():
    cpu_only = "--cpu-only" in sys.argv
    os.environ["OMP_NUM_THREADS"] = "1"
    print("=== 1. Architecture Profiling, ONNX Export & 1-Core CPU Speed Benchmark ===")
    rows = []
    with tempfile.TemporaryDirectory(prefix="hp_verify_") as td:
        for name in PRESETS:
            cfg = make_preset_config(name)
            model = HSPENet(cfg).eval()
            n_params = sum(p.numel() for p in model.parameters())
            rf_l, rf_r = model.receptive_field_frames()
            sym_err = check_time_symmetry(model) if (not cfg.causal and (not cfg.use_bigru or cfg.symmetric_bigru)) else float("nan")

            onnx_path = Path(td) / f"{name}.onnx"
            rep = export_model_to_onnx(model, onnx_path, verify=True)
            cpu_xrt = benchmark_onnx_1core(onnx_path, seconds=10.0)

            stream_err = float("nan")
            if name in ("tcn_offline", "tcn_realtime"):
                stream_err = check_streaming_equivalence(onnx_path, causal=cfg.causal)

            # GPU forward speed (skipped in --cpu-only mode to avoid touching user's active GPU!)
            gpu_xrt = float("nan")
            if (not cpu_only) and torch.cuda.is_available():
                m_gpu = model.cuda().eval()
                x_gpu = torch.from_numpy(make_test_signal(10.0))[None].cuda()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    m_gpu(x_gpu)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(30):
                        m_gpu(x_gpu)
                    torch.cuda.synchronize()
                    gpu_xrt = (30 * 10.0) / (time.perf_counter() - t0)
                del m_gpu, x_gpu
                torch.cuda.empty_cache()

            row = {
                "preset": name,
                "params": n_params,
                "onnx_kb": round(rep["onnx_bytes"] / 1024.0, 1),
                "cpu_1core_xrt": round(cpu_xrt, 1),
                "gpu_xrt": round(gpu_xrt, 0),
                "onnx_pitch_err_c": rep["max_pitch_err_cents"],
                "onnx_conf_err": rep["max_conf_err"],
                "rf_ms": f"-{rf_l*10}/+{rf_r*10}",
                "sym_err": round(sym_err, 5) if np.isfinite(sym_err) else None,
                "stream_err": round(stream_err, 5) if np.isfinite(stream_err) else None,
            }
            rows.append(row)
            print(
                f"  {name:14s} | params={n_params:7,d} | ONNX={row['onnx_kb']:6.1f} KB | "
                f"1-core CPU={row['cpu_1core_xrt']:5.1f}x RT | GPU={row['gpu_xrt']:5.0f}x RT | "
                f"ONNX err={row['onnx_pitch_err_c']:.4f}c / {row['onnx_conf_err']:.5f} | "
                f"RF={row['rf_ms']} ms | sym={row['sym_err']} | stream={row['stream_err']}",
                flush=True,
            )

    print("\n=== 2. Zero-Leakage Dataset Audit ===")
    eval_corpora = sorted(p.name for p in (ROOT / "dataset/eval").iterdir() if p.is_dir())
    train_corpora = sorted(
        p.name for p in (ROOT / "dataset/train").iterdir() if p.is_dir() and p.name != "augmentation"
    )
    overlap = set(eval_corpora) & set(train_corpora)
    print(f"  Eval corpora  ({len(eval_corpora)}): {eval_corpora}")
    print(f"  Train corpora ({len(train_corpora)}): {train_corpora}")
    assert not overlap, f"DATA LEAKAGE DETECTED: {overlap}"
    print("  Overlap check: PASS (0 overlapping corpora)")

    Path(ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "architecture_profile.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
