"""Assemble and cryptographically verify the standalone HSPE release bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from hspe import HSPE


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_onnx_runtime(onnx_path: Path, expect_causal: bool) -> dict:
    det = HSPE(str(onnx_path), device="cpu", threads=1)
    if det.causal != expect_causal:
        raise RuntimeError(f"{onnx_path}: expected causal={expect_causal}, got {det.causal}")
    t = np.arange(16000, dtype=np.float32) / 16000.0
    sig = (0.4 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)
    res = det.detect(sig, sample_rate=16000, fmin=50.0, fmax=2000.0)
    mid = res.pitch_hz[20:-20]
    med_hz = float(np.median(mid))
    err_cents = abs(1200.0 * np.log2(med_hz / 440.0))
    if err_cents > 15.0:
        raise RuntimeError(f"{onnx_path}: 440 Hz tone test failed (median={med_hz:.2f} Hz, err={err_cents:.2f}c)")

    out = {
        "causal": det.causal,
        "tone_440_median_hz": round(med_hz, 4),
        "tone_440_err_cents": round(err_cents, 4),
        "tone_440_median_conf": round(float(np.median(res.confidence[20:-20])), 4),
    }

    if expect_causal:
        stream = det.stream(fmin=50.0, fmax=2000.0)
        chunks = [320, 457, 160, 1280, 913]
        pos, idx = 0, 0
        ps, cs = [], []
        while pos < len(sig):
            step = chunks[idx % len(chunks)]
            r = stream.push(sig[pos : pos + step], sample_rate=16000)
            if len(r.pitch_hz):
                ps.append(r.pitch_hz)
                cs.append(r.confidence)
            pos += step
            idx += 1
        tail = stream.flush()
        if len(tail.pitch_hz):
            ps.append(tail.pitch_hz)
            cs.append(tail.confidence)
        p_s = np.concatenate(ps)
        c_s = np.concatenate(cs)
        max_p_diff = float(np.max(np.abs(p_s - res.pitch_hz)))
        max_c_diff = float(np.max(np.abs(c_s - res.confidence)))
        if max_p_diff > 1e-3 or max_c_diff > 1e-4:
            raise RuntimeError(f"{onnx_path}: stream vs batch mismatch (pitch={max_p_diff}, conf={max_c_diff})")
        out["stream_max_pitch_diff_hz"] = max_p_diff
        out["stream_max_conf_diff"] = max_c_diff
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, default=Path("runs/finals/decision.json"))
    parser.add_argument("--offline-dir", type=Path, default=None, help="Override offline run directory (e.g. 65-epoch winning architecture fit)")
    parser.add_argument("--realtime-dir", type=Path, default=Path("runs/final_realtime_clean"))
    parser.add_argument("--full-bench", type=Path, default=Path("runs/full_benchmark"))
    parser.add_argument("--mir1k", type=Path, default=Path("runs/independent_eval/mir1k"))
    parser.add_argument("--out", type=Path, default=Path("release"))
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    decision = json.loads(args.decision.read_text())
    selected_id = decision["selected_checkpoint"]
    if args.offline_dir is not None:
        off_dir = args.offline_dir.resolve()
        offline_onnx_src = off_dir / "model.onnx"
        offline_pt_src = off_dir / "weights.pt"
        offline_label = off_dir.name
        off_exp = json.loads((off_dir / "export.json").read_text()) if (off_dir / "export.json").is_file() else {}
        off_val = json.loads((off_dir / "validation.json").read_text()) if (off_dir / "validation.json").is_file() else {}
    else:
        offline_onnx_src = Path(decision["selected_model_onnx"])
        offline_pt_src = Path(decision["selected_weights_pt"])
        offline_label = selected_id
        off_exp = {}
        off_val = {}
        if sha256_file(offline_onnx_src) != decision["selected_onnx_sha256"]:
            raise RuntimeError("Offline ONNX SHA-256 does not match decision.json!")

    copied: list[Path] = []
    def copy_file(src: Path, dst_name: str) -> Path:
        dst = out / dst_name
        shutil.copy2(src, dst)
        copied.append(dst)
        return dst

    off_onnx = copy_file(offline_onnx_src, "hspe_offline.onnx")
    copy_file(offline_pt_src, "hspe_offline.pt")
    off_check = verify_onnx_runtime(off_onnx, expect_causal=False)

    manifest = {
        "offline": {
            "source_run": offline_label,
            "protocol_selected_35ep_checkpoint": selected_id,
            "winner_architecture": decision["winner_architecture"],
            "winner_preset": decision["winner_preset"],
            "decision_step": decision["decision_step"],
            "onnx_file": "hspe_offline.onnx",
            "onnx_bytes": off_onnx.stat().st_size,
            "onnx_sha256": sha256_file(off_onnx),
            "weights_file": "hspe_offline.pt",
            "weights_sha256": sha256_file(out / "hspe_offline.pt"),
            "params": off_exp.get("params", 585955),
            "validation": off_val or None,
            "runtime_check": off_check,
        }
    }

    rt_onnx_src = args.realtime_dir / "model.onnx"
    rt_pt_src = args.realtime_dir / "weights.pt"
    if rt_onnx_src.is_file() and rt_pt_src.is_file():
        rt_onnx = copy_file(rt_onnx_src, "hspe_realtime.onnx")
        copy_file(rt_pt_src, "hspe_realtime.pt")
        rt_check = verify_onnx_runtime(rt_onnx, expect_causal=True)
        rt_exp = json.loads((args.realtime_dir / "export.json").read_text()) if (args.realtime_dir / "export.json").is_file() else {}
        rt_cfg = json.loads((args.realtime_dir / "config.json").read_text()) if (args.realtime_dir / "config.json").is_file() else {}
        manifest["realtime"] = {
            "source_run": args.realtime_dir.name,
            "preset": rt_cfg.get("preset", "tcn_realtime_v2" if rt_cfg.get("use_bigru") else "tcn_realtime"),
            "onnx_file": "hspe_realtime.onnx",
            "onnx_bytes": rt_onnx.stat().st_size,
            "onnx_sha256": sha256_file(rt_onnx),
            "weights_file": "hspe_realtime.pt",
            "weights_sha256": sha256_file(out / "hspe_realtime.pt"),
            "params": rt_exp.get("params"),
            "runtime_check": rt_check,
        }

    # Copy protocol, split metadata, and evaluation reports (sanitizing local workspace prefixes)
    repo_prefix = str(Path.cwd().resolve()) + "/"
    for src, dst_name in (
        (Path("runs/finals/PROTOCOL.md"), "PROTOCOL.md"),
        (Path("runs/finals/DECISION.md"), "DECISION.md"),
        (Path("runs/finals/decision.json"), "decision.json"),
        (Path("runs/finals/split.json"), "splits_singer_disjoint.json"),
        (Path("runs/finals/audit.json"), "split_audit.json"),
        (args.full_bench / "BENCHMARK_REPORT.md", "BENCHMARK_REPORT.md"),
        (args.full_bench / "full_summary.json", "full_summary.json"),
        (args.full_bench / "overview.csv", "benchmark_overview.csv"),
        (args.mir1k / "MIR1K_REPORT.md", "MIR1K_REPORT.md"),
        (args.mir1k / "mir1k_results.json", "mir1k_results.json"),
    ):
        if src.is_file():
            dst = copy_file(src, dst_name)
            if dst_name in ("DECISION.md", "decision.json", "PROTOCOL.md"):
                txt = dst.read_text()
                if repo_prefix in txt:
                    dst.write_text(txt.replace(repo_prefix, ""))

    manifest_path = out / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    copied.append(manifest_path)

    # Write SHA256SUMS (relative to release/)
    sums_lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(copied, key=lambda x: x.name)]
    (out / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n")
    print(f"[release] Packaged {len(copied)} verified files into {out}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
