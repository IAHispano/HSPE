"""Assemble and run the expanded multi-tracker pitch-benchmark v2.1 comparison.

Never modifies runs/bench_baseline or runs/finals. Copies baseline cells into a fresh
output directory, adds HSPE-Offline (winning checkpoint) and HSPE-Realtime, evaluates
all additional locally installed trackers (Praat, SHS, Harvest, DIO, pYIN, plus optional
FCPE/PESTO via an isolated python if provided), and generates the full v2.1 report.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def copy_and_relabel_hspe(src_cells: Path, dst_cells: Path, new_name: str) -> None:
    run_meta = json.loads((src_cells / "run.json").read_text())
    for corpus in run_meta["corpora"]:
        for panel in run_meta["design"]["panels"]:
            src_cell = src_cells / corpus / panel / "HSPE.json"
            raw = json.loads(src_cell.read_text())
            raw["metadata"]["algorithm_name"] = new_name
            out_dir = dst_cells / corpus / panel
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{new_name}.json").write_text(json.dumps(raw, separators=(",", ":")))

    probe = json.loads((src_cells / "probe_HSPE.json").read_text())
    probe["algorithm_name"] = new_name
    (dst_cells / f"probe_{new_name}.json").write_text(json.dumps(probe, separators=(",", ":")))

    dst_run_path = dst_cells / "run.json"
    dst_run = json.loads(dst_run_path.read_text())
    dst_run.setdefault("probe", {})[new_name] = probe["bands"]
    dst_run_path.write_text(json.dumps(dst_run, separators=(",", ":")))

    spd = json.loads((src_cells / "speed_HSPE.json").read_text())
    spd["metadata"]["algorithm_name"] = new_name
    (dst_cells / f"speed_{new_name}.json").write_text(json.dumps(spd, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dir", type=Path, required=True, help="Winning offline run directory")
    parser.add_argument("--realtime-dir", type=Path, default=None, help="Trained realtime run directory")
    parser.add_argument("--out", type=Path, default=Path("runs/full_benchmark"))
    parser.add_argument("--eval-data", type=Path, default=Path("dataset/eval"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--extra-algos",
        nargs="*",
        default=["Praat", "SHS", "Harvest", "DIO", "pYIN"],
        help="Additional pitch-benchmark trackers installed in the current venv",
    )
    parser.add_argument(
        "--alt-python",
        type=Path,
        default=None,
        help="Optional isolated Python executable for extra trackers (e.g. FCPE, PESTO)",
    )
    parser.add_argument(
        "--alt-algos",
        nargs="*",
        default=[],
        help="Trackers to run using --alt-python",
    )
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    out_dir = args.out.resolve()
    cells_dir = out_dir / "cells"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed cells directory cleanly from cached SwiftF0 + RMVPE baseline (if not already populated)
    if not (cells_dir / "run.json").is_file():
        shutil.copytree(project_root / "runs" / "bench_baseline", cells_dir)
        base_rep = cells_dir / "REPORT.md"
        if base_rep.exists():
            base_rep.rename(cells_dir / "BASELINES.md")

    # Add HSPE (offline winner) and optional HSPE-Realtime
    copy_and_relabel_hspe(args.offline_dir / "bench_cells", cells_dir, "HSPE")
    if args.realtime_dir is not None and (args.realtime_dir / "bench_cells" / "run.json").is_file():
        copy_and_relabel_hspe(args.realtime_dir / "bench_cells", cells_dir, "HSPE-Realtime")

    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }

    # Run extra trackers in current venv
    if args.extra_algos:
        print(f"[full-bench] Running {args.extra_algos} on {args.eval_data}...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(project_root / "pitch-benchmark" / "run.py"),
                "--dataset",
                str(args.eval_data),
                "--out",
                str(cells_dir),
                "--algorithms",
                *args.extra_algos,
                "--workers",
                str(args.workers),
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                sys.executable,
                str(project_root / "pitch-benchmark" / "speed.py"),
                "--out",
                str(cells_dir),
                "--algorithms",
                *args.extra_algos,
            ],
            check=True,
            env=env,
        )

    # Optional isolated env trackers (e.g. FCPE, PESTO)
    if args.alt_python and args.alt_algos:
        print(f"[full-bench] Running {args.alt_algos} via {args.alt_python}...", flush=True)
        subprocess.run(
            [
                str(args.alt_python),
                str(project_root / "pitch-benchmark" / "run.py"),
                "--dataset",
                str(args.eval_data),
                "--out",
                str(cells_dir),
                "--algorithms",
                *args.alt_algos,
                "--workers",
                str(args.workers),
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                str(args.alt_python),
                str(project_root / "pitch-benchmark" / "speed.py"),
                "--out",
                str(cells_dir),
                "--algorithms",
                *args.alt_algos,
            ],
            check=True,
            env=env,
        )

    # Generate official pitch-benchmark report
    report_path = out_dir / "BENCHMARK_REPORT.md"
    shutil.copy(project_root / "pitch-benchmark" / "BENCHMARK.md", report_path)
    subprocess.run(
        [
            sys.executable,
            str(project_root / "pitch-benchmark" / "report.py"),
            "--cells",
            str(cells_dir),
            "--out",
            str(report_path),
        ],
        check=True,
        env=env,
    )

    # Also export structured summary JSON + CSV using score.py
    sys.path.insert(0, str(project_root / "pitch-benchmark"))
    import score  # noqa: E402
    import numpy as np  # noqa: E402

    run_meta = score.load_run(str(cells_dir))
    design = score.Design(**run_meta["design"])
    raw_cells = score.load_cells(str(cells_dir))
    res = score.score_all(raw_cells, design)
    idx = score.index_cells(raw_cells)
    datasets = res["datasets"]
    default_ti = int(np.argmin(np.abs(score.THRESHOLDS - 0.5)))

    speed_map = {}
    for sc in score.load_speed_cells(str(cells_dir)):
        a = sc["metadata"]["algorithm_name"]
        speed_map[a] = {
            "cpu_xrt": score.speed_factor(sc),
            "cpu_sd": score.speed_sd(sc) if sc["results"]["run_ms"] else None,
        }

    probe_map = {}
    for p in sorted(cells_dir.glob("probe_*.json")):
        d = json.loads(p.read_text())
        a = d["algorithm_name"]
        offsets = [abs(b["offset_ms"]) for b in d["bands"] if b["offset_ms"] is not None]
        probe_map[a] = {
            "worst_abs_offset_ms": max(offsets) if offsets else None,
            "measured_bands": len(offsets),
            "total_bands": len(d["bands"]),
            "bands": d["bands"],
        }

    overview: list[dict[str, Any]] = []
    by_corpus: dict[str, dict[str, float]] = {}
    by_condition: dict[str, dict[str, float]] = {}
    for algo in res["order"]:
        s = res["algos"][algo]
        ti = int(s["theta_idx"])
        def_panels = {p: score.panel_score(idx, algo, p, default_ti, datasets) for p in design.scored}
        def_f1 = score.headline(def_panels, design)
        by_corpus[algo] = {
            ds: float(
                np.mean(
                    [float(score.pitch_f1(idx[(ds, p, algo)].sums(idx[(ds, p, algo)].scored))[ti]) for p in design.scored]
                )
            )
            for ds in datasets
        }
        by_condition[algo] = {
            ("clean" if p == design.identity else design.labels[p]): score.panel_score(idx, algo, p, ti, datasets)
            for p in (design.identity, *design.scored)
        }
        lad = s["ladder"] or {"rungs": {}, "octave_up": None, "octave_down": None}
        dom = s.get("dominance", {})
        overview.append(
            {
                "tracker": algo,
                "pitch_f1": s["score"],
                "ci_low": s["ci"][0],
                "ci_high": s["ci"][1],
                "voicing_f1": s["voicing_f1"],
                "clean_pitch_f1": s["identity"],
                "default_pitch_f1": def_f1,
                "theta": s["theta"],
                "beats": dom.get("beats"),
                "loses_to": dom.get("loses_to"),
                "undetermined": dom.get("undetermined"),
                "worst_abs_offset_ms": probe_map.get(algo, {}).get("worst_abs_offset_ms"),
                "measured_bands": probe_map.get(algo, {}).get("measured_bands"),
                "cpu_xrt": speed_map.get(algo, {}).get("cpu_xrt"),
                "cpu_sd": speed_map.get(algo, {}).get("cpu_sd"),
                "<10c": lad["rungs"].get("<10c"),
                "<25c": lad["rungs"].get("<25c"),
                "<50c": lad["rungs"].get("<50c"),
                "<200c": lad["rungs"].get("<200c"),
                "octave_up": lad.get("octave_up"),
                "octave_down": lad.get("octave_down"),
            }
        )

    # Paired bootstrap contrasts of HSPE vs every other ranked tracker
    contrasts = []
    if "HSPE" in res["reps"]:
        for other in res["order"]:
            if other == "HSPE":
                continue
            diff = res["reps"]["HSPE"] - res["reps"][other]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            contrasts.append(
                {
                    "first": "HSPE",
                    "second": other,
                    "delta": res["algos"]["HSPE"]["score"] - res["algos"][other]["score"],
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "excludes_zero": bool(lo > 0 or hi < 0),
                }
            )

    with (out_dir / "overview.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(overview[0].keys()))
        w.writeheader()
        w.writerows(overview)

    score.write_json(
        str(out_dir / "full_summary.json"),
        {
            "order": res["order"],
            "incomplete": res["incomplete"],
            "overview": overview,
            "by_corpus": by_corpus,
            "by_condition": by_condition,
            "contrasts": contrasts,
            "probes": probe_map,
            "speeds": speed_map,
        },
    )
    print(f"[full-bench] Done! Report: {report_path}")
    for row in overview:
        print(
            f"  {row['tracker']:<15} F1={row['pitch_f1']:.4f} [{row['ci_low']:.4f},{row['ci_high']:.4f}] "
            f"Voic={row['voicing_f1']:.4f} Beats={row['beats']} Loses={row['loses_to']} "
            f"Lag={row['worst_abs_offset_ms']} Speed={row['cpu_xrt']:.1f}x"
        )


if __name__ == "__main__":
    main()
