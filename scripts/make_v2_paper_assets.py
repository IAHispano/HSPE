"""Generate all data-driven LaTeX tables, scalar macros, and vector PDF figures
for the HSPE v2 technical paper directly from verified benchmark JSON artifacts.

Usage:
  .venv/bin/python scripts/make_v2_paper_assets.py          # Final mode (requires definitive v2 runs)
  .venv/bin/python scripts/make_v2_paper_assets.py --draft  # Draft mode (falls back if v2 runs still training)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pitch-benchmark"))
sys.path.insert(0, str(REPO / "scripts"))
import score as pb_score  # noqa: E402
import make_arch_figure as arch_svg  # noqa: E402

# Published pitch-benchmark v2.1 background references (Ryzen 9 8945HS, identical eval corpora)
PUBLISHED_V21_REF = {
    "TorchCREPE": (0.691, 0.4),
    "CREPE": (0.689, 0.4),
    "RAPT": (0.640, 1276.6),
    "HarmoF0": (0.639, 4.1),
    "SWIPE": (0.610, 50.3),
    "SPICE": (0.602, 86.2),
    "YAAPT": (0.560, 50.5),
    "PENN": (0.560, 4.7),
    "BasicPitch": (0.557, 59.7),
}

EXTERNAL_TRACKERS = [
    "AstraF0",
    "SwiftF0",
    "RMVPE",
    "FCPE",
    "PESTO",
    "SHS",
    "Praat",
    "Harvest",
    "DIO",
    "pYIN",
]

# Unified AI Hispano / HSVC publication palette (synced with paper RGB 27, 79, 114)
PALETTE = {
    "v2_off": "#1B4F72",      # C_NAVY
    "v2_fast": "#0E8A7D",     # C_TEAL
    "v2_fast_dk": "#0B6E64",  # C_TEAL_DK
    "v11_off": "#64748B",     # slate mid
    "v11_fast": "#94A3B8",    # slate light
    "astra": "#0284C7",       # sky blue (matches HSPE v1 / HSVC)
    "swift": "#D95F02",       # C_CORAL
    "rmvpe": "#DC2626",       # crimson red
    "fcpe": "#7C3AED",        # C_PURPLE
    "pesto": "#C2185B",       # C_PINK
    "praat": "#475569",       # C_SLATE
    "harvest": "#94A3B8",     # C_SLATE_LT
    "ink": "#0F172A",         # C_INK
    "grid": "#E2E8F0",        # C_GRID
    "card_bg": "#FAFBFD",     # C_CARD_BG
    "card_edge": "#D8E2EE",   # C_CARD_EDGE
    "neg": "#DC2626",
}


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
            "axes.facecolor": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.alpha": 0.85,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def wrap_rounded_cards(fig: plt.Figure, axes: list, titles: list) -> None:
    """Wrap two-panel figure axes in aligned subtle rounded cards matching HSVC / HSPE v1 style."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = []
    for ax in axes:
        bb = ax.get_tightbbox(renderer)
        p0 = inv.transform((bb.x0, bb.y0))
        p1 = inv.transform((bb.x1, bb.y1))
        boxes.append([p0[0] - 0.012, p0[1] - 0.022, p1[0] + 0.014, p1[1] + 0.024])
    gy0 = min(b[1] for b in boxes)
    gy1 = max(b[3] for b in boxes)
    for b in boxes:
        b[1], b[3] = gy0, gy1
    if len(boxes) == 2 and boxes[1][0] - boxes[0][2] < 0.016:
        mid = 0.5 * (boxes[0][2] + boxes[1][0])
        boxes[0][2] = mid - 0.008
        boxes[1][0] = mid + 0.008
    for txt, (x0, y0, x1, y1) in zip(titles, boxes):
        disp = txt.get_transform().transform(txt.get_position())
        fxy = inv.transform(disp)
        txt.set_transform(fig.transFigure)
        txt.set_position((0.5 * (x0 + x1), fxy[1]))
    for x0, y0, x1, y1 in boxes:
        w, h = x1 - x0, y1 - y0
        fig.patches.append(
            FancyBboxPatch(
                (x0 + 0.0018, y0 - 0.006),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.016",
                transform=fig.transFigure,
                facecolor=PALETTE["ink"],
                edgecolor="none",
                alpha=0.036,
                zorder=-20,
                clip_on=False,
            )
        )
        fig.patches.append(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.016",
                transform=fig.transFigure,
                facecolor=PALETTE["card_bg"],
                edgecolor=PALETTE["card_edge"],
                linewidth=0.95,
                zorder=-19,
                clip_on=False,
            )
        )


def load_hspe_cells(cells_dir: Path, alias: str) -> List[dict]:
    rows = []
    for p in sorted(cells_dir.glob("*/*/HSPE.json")):
        cell = json.loads(p.read_text())
        m, r = cell["metadata"], cell["results"]
        assert not m["crashed"] and not any(r["crashed"]) and r["clips"], f"Bad cell {p}"
        m["algorithm_name"] = alias
        rows.append(cell)
    assert len(rows) == 90, f"Expected 90 cells in {cells_dir}, got {len(rows)}"
    return rows


def load_external_cells(cells_dir: Path, names: List[str]) -> List[dict]:
    rows = []
    for name in names:
        matched = sorted(cells_dir.glob(f"*/*/{name}.json"))
        assert len(matched) == 90, f"Expected 90 cells for {name} in {cells_dir}, got {len(matched)}"
        for p in matched:
            cell = json.loads(p.read_text())
            cell["metadata"]["algorithm_name"] = name
            rows.append(cell)
    return rows


def read_probe_info(cells_dir: Path, algo_file: str = "HSPE") -> dict:
    p = cells_dir / f"probe_{algo_file}.json"
    if not p.is_file():
        return {"bands": [], "max_abs_ms": None, "n_bands": 0}
    raw = json.loads(p.read_text())
    bands = raw.get("bands", [])
    offs = [b["offset_ms"] for b in bands]
    valid = [abs(x) for x in offs if x is not None]
    return {
        "bands": offs,
        "max_abs_ms": max(valid) if valid else None,
        "n_bands": len(valid),
    }


def read_speed_info(cells_dir: Path, algo_file: str = "HSPE") -> dict:
    p = cells_dir / f"speed_{algo_file}.json"
    if not p.is_file():
        return {"median": None, "sd": None, "rounds": []}
    raw = json.loads(p.read_text())
    run_ms = raw.get("results", {}).get("run_ms", [])
    if not run_ms:
        return {"median": None, "sd": None, "rounds": []}
    xrt = [10000.0 / float(ms) for ms in run_ms]
    return {
        "median": float(np.median(xrt)),
        "mean": float(np.mean(xrt)),
        "sd": float(np.std(xrt, ddof=1)) if len(xrt) > 1 else 0.0,
        "rounds": xrt,
    }


def read_export_info(run_dir: Path) -> dict:
    ep = run_dir / "export.json"
    onnx_p = run_dir / "model.onnx"
    info = {
        "params": None,
        "onnx_bytes": onnx_p.stat().st_size if onnx_p.is_file() else None,
        "max_pitch_err_cents": None,
        "max_conf_err": None,
    }
    if ep.is_file():
        raw = json.loads(ep.read_text())
        info.update({k: raw.get(k, info.get(k)) for k in info})
    return info


def score_pool(rows: List[dict], design: pb_score.Design) -> dict:
    idx = pb_score.index_cells(rows)
    res = pb_score.score_all(rows, design)
    default_ti = int(np.argmin(np.abs(pb_score.THRESHOLDS - 0.5)))
    datasets = res["datasets"]
    algos_out = {}
    for name, m in res["algos"].items():
        sel = [c for (d, p, t), c in idx.items() if t == name and p in design.scored]
        def05 = float(np.mean([pb_score.pitch_f1(c.sums(c.scored))[default_ti] for c in sel]))
        corpora = {
            d: float(np.mean([pb_score.pitch_f1(c.sums(c.scored))[m["theta_idx"]] for c in sel if c.dataset == d]))
            for d in datasets
        }
        # Also extract OSFGlottis identity vs level and URMP scene
        osfg_id = float(pb_score.pitch_f1(idx[("OSFGlottis", "identity", name)].sums(idx[("OSFGlottis", "identity", name)].scored))[m["theta_idx"]])
        osfg_lv = float(pb_score.pitch_f1(idx[("OSFGlottis", "level", name)].sums(idx[("OSFGlottis", "level", name)].scored))[m["theta_idx"]])
        urmp_sc = float(pb_score.pitch_f1(idx[("URMP", "scene", name)].sums(idx[("URMP", "scene", name)].scored))[m["theta_idx"]])
        algos_out[name] = {
            "score": float(m["score"]),
            "ci": [float(m["ci"][0]), float(m["ci"][1])],
            "default_05": def05,
            "voicing_f1": float(m["voicing_f1"]),
            "clean": float(m["identity"]),
            "theta": float(m["theta"]),
            "theta_idx": int(m["theta_idx"]),
            "panels": {k: float(v) for k, v in m["panels"].items()},
            "corpora": corpora,
            "rungs": {k: float(v) for k, v in m["ladder"]["rungs"].items()},
            "oct_up": float(m["ladder"]["octave_up"]),
            "oct_down": float(m["ladder"]["octave_down"]),
            "beats": int(m.get("dominance", {}).get("beats", 0)),
            "loses_to": int(m.get("dominance", {}).get("loses_to", 0)),
            "undetermined": int(m.get("dominance", {}).get("undetermined", 0)),
            "osfg_identity": osfg_id,
            "osfg_level": osfg_lv,
            "urmp_scene": urmp_sc,
        }
    return {"algos": algos_out, "reps": res["reps"], "datasets": datasets}


def paired_delta(reps: dict, a: str, b: str) -> dict:
    diff = (reps[a] - reps[b]) * 100.0
    lo, hi = np.percentile(diff, [2.5, 97.5])
    # Point estimate uses the full score difference, CI from bootstrap reps
    return {
        "mean_pp": float(np.mean(diff)),
        "ci_pp": [float(lo), float(hi)],
        "sig_pos": bool(lo > 0.0),
        "sig_neg": bool(hi < 0.0),
    }


def fmt_pp_delta(val_pp: float, ci_pp: Optional[List[float]] = None, bold_sig: bool = True) -> str:
    sign = "+" if val_pp >= 0 else "$-$"
    s = f"{sign}{abs(val_pp):.2f}"
    if ci_pp is not None:
        lo, hi = ci_pp
        sig = (lo > 0) or (hi < 0)
        lo_s = f"+{lo:.2f}" if lo >= 0 else f"$-${abs(lo):.2f}"
        hi_s = f"+{hi:.2f}" if hi >= 0 else f"$-${abs(hi):.2f}"
        out = f"{s} [{lo_s}, {hi_s}]"
        return f"\\textbf{{{out}}}" if (bold_sig and sig) else out
    return s


def read_mir1k_from_run(run_dir: Path) -> Optional[dict]:
    p = run_dir / "v2_summary.json"
    if not p.is_file():
        return None
    s = json.loads(p.read_text())
    if not s.get("mir1k_macro"):
        return None
    m = s["mir1k_macro"][0]
    by_c = {row["condition"]: row for row in s.get("mir1k_by_cond", [])}
    return {
        "macro": float(m["mean_pitch_f1_50c"]),
        "ci": [float(m["ci_low"]), float(m["ci_high"])],
        "voicing_f1": float(m["mean_voicing_f1"]),
        "rpa_50c": float(m["mean_rpa_50c"]),
        "rpa_10c": float(m["mean_rpa_10c"]),
        "octave_err_pct": float(m["mean_octave_err_pct"]),
        "clean": float(by_c["clean"]["pitch_f1_50c"]),
        "mix_+10dB": float(by_c["mix_+10dB"]["pitch_f1_50c"]),
        "mix_+5dB": float(by_c["mix_+5dB"]["pitch_f1_50c"]),
        "mix_0dB": float(by_c["mix_0dB"]["pitch_f1_50c"]),
    }


def read_stress_and_natural(run_dir: Path) -> Tuple[Optional[dict], Optional[dict]]:
    p = run_dir / "v2_summary.json"
    if p.is_file():
        s = json.loads(p.read_text())
        return s.get("stress"), s.get("natural")
    return None, None


# ---------------------------------------------------------------------------
# Figure 1: HSPE v2 Architecture Diagram (Pure-Vector SVG -> PDF via rsvg-convert,
# matching HSVC / HSPE v1 house visual language)
# ---------------------------------------------------------------------------
def make_fig1_architecture(data: dict, out_pdf: Path) -> None:
    cv = arch_svg.SVGCanvas(1190, 444)

    R1_CY = 126.0
    R2_CY = 236.0
    R3_CY = 370.0
    MID_12 = 0.5 * (R1_CY + R2_CY)

    def c_y(cy: float, h: float) -> float:
        return cy - h / 2.0

    off = data["v2_off_meta"]
    fst = data["v2_fast_meta"]
    m_off = data["main_12"]["HSPE v2"]
    m_fst = data["main_12"]["HSPE-Fast v2"]

    off_p = f"{off['params']/1e6:.2f}M" if off["params"] else "1.12M"
    off_mb = f"{off['onnx_bytes']/1e6:.2f}" if off["onnx_bytes"] else "6.58"
    off_spd = f"{m_off['cpu_xrt']:.1f}× RT" if m_off["cpu_xrt"] else "62.0× RT"
    off_10c = f"{m_off['rungs']['<10c']*100:.1f}%"
    off_oct = f"{m_off['oct_up']*100:.2f}/{m_off['oct_down']*100:.2f}%"

    fst_p = f"{fst['params']/1e3:.0f}k" if fst["params"] else "122k"
    fst_mb = f"{fst['onnx_bytes']/1e6:.2f}" if fst["onnx_bytes"] else "0.96"
    fst_spd = f"{m_fst['cpu_xrt']:.0f}× RT" if m_fst["cpu_xrt"] else "277× RT"

    # Top Legend Row
    ly = 16.0
    lx = 335.0
    legend_items = [
        (0,   arch_svg.SLATE,     "arrow-slate", "",    "Spectral / Feature Flow"),
        (168, arch_svg.TEAL_DARK, "arrow-teal",  "",    "Phase / Gain-Inv. RMS"),
        (328, arch_svg.CORAL,     "arrow-coral", "5,3", "Offline vs. Causal Branch"),
    ]
    for dx, col, mk, dash, lbl in legend_items:
        x0 = lx + dx
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        cv.add(
            "overlays",
            f'<line x1="{x0}" y1="{ly}" x2="{x0 + 20}" y2="{ly}" stroke="{col}" '
            f'stroke-width="1.8" stroke-linecap="round"{dash_attr} marker-end="url(#{mk})"/>',
        )
        cv.add(
            "overlays",
            f'<text x="{x0 + 26}" y="{ly + 3.4}" font-family="{arch_svg.FONT_SANS}" '
            f'font-size="8.9" font-weight="600" fill="{col}">{arch_svg.rich_svg_text(lbl)}</text>',
        )

    # Three Disjoint Stage Zones (exact HSPE / HSVC house grammar)
    cv.zone_rect(
        174, 32, 414, 398,
        title="I. Gain-Invariant Complex Frontend",
        subtitle="32.7–2134 Hz · B=36",
        fill=arch_svg.TEAL_TINT, stroke=arch_svg.TEAL_BORDER, pill_bg=arch_svg.TEAL,
    )
    cv.zone_rect(
        614, 32, 290, 268,
        title="II. Simplified Backbone (No FiLM)",
        subtitle="PixelShuffle",
        fill=arch_svg.NAVY_TINT, stroke="#BFD7EE", pill_bg=arch_svg.NAVY,
    )
    cv.zone_rect(
        938, 32, 238, 398,
        title="III. Pitch & Minimal Conf. Heads",
        fill=arch_svg.SLATE_BG, stroke="#BFD7EE", pill_bg=arch_svg.NAVY, dashed=True,
    )

    # Column 1: 16 kHz Audio Input
    cv.card(
        14, c_y(MID_12, 88), 132, 88,
        title="16 kHz Audio",
        lines=[
            ("Hop 160 (10 ms)", arch_svg.TEXT_MUTED, 9.1, "500"),
            ("100 Hz native grid", arch_svg.NAVY, 9.1, "600"),
            ("Gate 10^{-5} (−100 dB)", arch_svg.SLATE_MID, 8.4, "500"),
        ],
        fill_grad="grad-white", border="#94A3B8", rx=14,
        chip=("16 kHz", arch_svg.WHITE, arch_svg.SLATE),
    )

    # Stage I: Multi-Res STFT, Dual Phase Coherence, Harmonic-Valley Stack, Gain-Inv RMS Contrasts
    cv.card(
        190, c_y(R1_CY, 80), 180, 80,
        title="3-Win Factored STFT",
        lines=[
            ("30 / 60 / 120 ms Hann", arch_svg.INK, 9.1, "500"),
            ("Per-Frame RMS Log-Mag", arch_svg.TEAL_DARK, 9.0, "600"),
            ("3 × 286 log-freq bins", arch_svg.SLATE_MID, 8.5, "500"),
        ],
        fill_grad="grad-white", border=arch_svg.TEAL_BORDER,
        chip=("3×STFT", arch_svg.WHITE, arch_svg.TEAL_DARK),
    )
    cv.card(
        190, c_y(R2_CY, 80), 180, 80,
        title="Phase Coherence & IFD",
        lines=[
            ("60 ms cross-spec (+160 p)", arch_svg.INK, 9.0, "500"),
            ("Zero atan2 · strict [−1, 1]", arch_svg.SLATE_MID, 8.5, "500"),
            ("Shift-equivariant log-*f*", arch_svg.TEAL_DARK, 9.0, "600"),
        ],
        fill_grad="grad-white", border=arch_svg.TEAL_BORDER,
        chip=("Re / Im", arch_svg.WHITE, arch_svg.TEAL_DARK),
    )
    cv.card(
        402, c_y(MID_12, 194), 170, 194,
        title="Harmonic–Valley Stack",
        lines=[
            ("Exact integer bin slices", arch_svg.INK, 9.1, "600"),
            ("(0.0–2.2 c · F: 286→219)", arch_svg.SLATE_MID, 8.5, "500"),
            ("11 mag: *h* ∈ {0.5, 1, 1.5,", arch_svg.TEXT_MUTED, 8.6, "500"),
            ("2, 2.5, 3, 4, 5, 6, 7, 8}", arch_svg.TEXT_MUTED, 8.6, "500"),
            ("5 phase: *h* ∈ {0.5, 1..4}", arch_svg.TEXT_MUTED, 8.6, "500"),
            ("+23% faster · −16% params", arch_svg.TEAL_DARK, 8.9, "600"),
        ],
        fill_grad="grad-teal", border=arch_svg.TEAL,
        chip=("43×219×*T*", arch_svg.TEAL_SOFT, arch_svg.TEAL_DARK),
        line_h=16.4,
    )
    cv.card(
        190, c_y(R3_CY, 76), 382, 76,
        title="3-d Scale-Invariant RMS Contrasts",
        lines=[
            ("Offline: log-RMS minus clip mean, clip max, 1.01 s centered avg", arch_svg.TEAL_DARK, 8.8, "600"),
            ("Causal Fast: minus 0.32 s avg, 1.28 s peak-max, 1.28 s avg (zero dBFS)", arch_svg.TEXT_MUTED, 8.4, "500"),
        ],
        fill_grad="grad-white", border=arch_svg.TEAL_BORDER,
        line_h=15.0,
    )

    # Stage II: Simplified Backbone + Offline / Causal Branch
    cv.card(
        630, c_y(R1_CY, 84), 258, 84,
        title="Stem + 5× Harmo-Temporal TCN",
        lines=[
            ("DW-Freq (*k*∈{5,7}, octave *d*_{f}=36 on blk 2,5)", arch_svg.INK, 8.7, "500"),
            ("DW-Time (*d*_{t}∈{1,1,2,4,8}) + 1×1 PW + ReLU", arch_svg.TEXT_MUTED, 8.7, "500"),
            ("Full 219-bin res · Zero FiLM · Zero Resize", arch_svg.NAVY, 8.8, "600"),
        ],
        fill_grad="grad-navy", border=arch_svg.NAVY_BORDER,
        chip=("TimeSym / Causal", arch_svg.WHITE, arch_svg.NAVY),
        title_size=10.3, line_h=13.5,
    )
    cv.card(
        630, c_y(R2_CY + 4, 84), 134, 84,
        title="2L-128 BiGRU",
        lines=[
            ("4× down → PixelShuffle", arch_svg.INK, 8.4, "500"),
            ("Clean sym. KL (λ=0.50)", arch_svg.SLATE_MID, 8.2, "500"),
            (f"{off_p} · {off_spd}", arch_svg.CORAL_DARK, 8.9, "700"),
        ],
        fill_grad="grad-coral", border=arch_svg.CORAL_BORDER,
        chip=("Offline", arch_svg.CORAL_SOFT, arch_svg.CORAL_DARK),
        title_size=10.1,
    )
    cv.card(
        774, c_y(R2_CY + 4, 84), 114, 84,
        title="Stateful 64-GRU",
        lines=[
            ("4× PixelShuffle · B=24", arch_svg.INK, 8.2, "500"),
            ("40 ms · Pad→Conv fused", arch_svg.SLATE_MID, 8.0, "500"),
            (f"{fst_p} · {fst_spd}", arch_svg.TEAL_DARK, 8.8, "700"),
        ],
        fill_grad="grad-teal", border=arch_svg.TEAL_BORDER,
        chip=("Fast", arch_svg.TEAL_SOFT, arch_svg.TEAL_DARK),
        title_size=10.0,
    )

    # Compact "Deleted from V1" pill note neatly underneath Stage II
    cv.card(
        614, c_y(R3_CY + 14, 48), 290, 48,
        title="Removed from V1 (zero loss, scale-inv. RMS)",
        lines=[
            ("FiLM · Bilinear Resize · Raw dBFS · Flatness/Band/Oct Cues", "#922B21", 8.0, "500"),
        ],
        fill_grad="grad-coral", border="#E6B0AA", stroke_width=1.0,
        title_size=8.7, line_h=12.5,
    )

    # Stage III: Pitch Head, Minimal Confidence Head, Output Card
    cv.card(
        952, c_y(R1_CY, 84), 198, 84,
        title="3-Bin Log-Hz Pitch Head",
        lines=[
            ("Proj 24→8 + 1×1 → 219 logits", arch_svg.INK, 8.8, "500"),
            ("Local softmax (±1 bin, 33.3 c)", arch_svg.TEXT_MUTED, 8.6, "500"),
            (f"{off_10c} <10 c · {off_oct} Oct", arch_svg.NAVY, 8.9, "700"),
        ],
        fill_grad="grad-out", border=arch_svg.NAVY, stroke_width=1.45,
        chip=("*f*_{0} (Hz)", arch_svg.WHITE, arch_svg.NAVY),
        title_size=10.5,
    )
    cv.card(
        952, c_y(R2_CY + 4, 86), 198, 86,
        title="Minimal Confidence Head",
        lines=[
            ("Attn Proj (8) + Neg. Entropy (1)", arch_svg.INK, 8.7, "500"),
            ("+ 3 Rel. RMS + GRU State Proj", arch_svg.TEXT_MUTED, 8.6, "500"),
            ("1L-48 BiGRU / 1D TCN + Platt", arch_svg.TEAL_DARK, 8.9, "700"),
        ],
        fill_grad="grad-white", border=arch_svg.TEAL, stroke_width=1.4,
        chip=("Conf [0,1]", arch_svg.TEAL_SOFT, arch_svg.TEAL_DARK),
        title_size=10.3,
    )

    # Output Card (exact HSPE v1 signature navy-pill output card)
    ox, oy, ow, oh = 952.0, c_y(R3_CY, 76), 198.0, 76.0
    cv.add(
        "cards",
        f'<rect x="{ox + 1.0:.1f}" y="{oy + 2.5:.1f}" width="{ow:.1f}" height="{oh:.1f}" rx="9.5" fill="#0F172A" opacity="0.05"/>',
    )
    cv.add(
        "cards",
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{ow:.1f}" height="{oh:.1f}" rx="9.5" '
        f'fill="url(#grad-out)" stroke="{arch_svg.NAVY}" stroke-width="1.5"/>',
    )
    ocx = ox + ow / 2.0
    cv.add(
        "cards",
        f'<text x="{ocx:.1f}" y="{oy + 24:.1f}" text-anchor="middle" font-family="{arch_svg.FONT_SANS}" '
        f'font-size="10.6" font-weight="700" fill="{arch_svg.INK}">100 Hz Output: (*t*, *f*_{{0}}, conf)</text>'
        .replace("*t*", '<tspan font-style="italic">t</tspan>')
        .replace("*f*_{0}", '<tspan font-style="italic">f</tspan><tspan dy="2.4" font-size="73%">0</tspan><tspan dy="-2.4" font-size="100%">&#8203;</tspan>'),
    )
    cv.add(
        "cards",
        f'<text x="{ocx:.1f}" y="{oy + 40:.1f}" text-anchor="middle" font-family="{arch_svg.FONT_SANS}" '
        f'font-size="8.4" font-weight="600" fill="{arch_svg.TEXT_MUTED}">Self-contained ONNX · Gain-Invariant</text>',
    )
    cv.pill_badge(
        ocx, oy + 49.0, f"{off_mb} MB Offline  ·  {fst_mb} MB Fast",
        bg=arch_svg.NAVY, fg=arch_svg.WHITE, font_size=8.3, height=19.0, anchor="middle", layer="cards",
    )

    # Wires
    cv.bezier((146, MID_12 - 12), (188, R1_CY), color=arch_svg.SLATE, marker="arrow-slate", start_port=True)
    cv.bezier((146, MID_12 + 12), (188, R2_CY), color=arch_svg.TEAL_DARK, marker="arrow-teal", start_port=True)

    cv.bezier((370, R1_CY), (400, R1_CY), color=arch_svg.SLATE, marker="arrow-slate", start_port=True, halo_color=arch_svg.TEAL_TINT)
    cv.bezier((370, R2_CY), (400, R2_CY), color=arch_svg.TEAL_DARK, marker="arrow-teal", start_port=True, halo_color=arch_svg.TEAL_TINT)

    # STFT RMS feed to 3-d Scale-Invariant RMS Contrasts (clean vertical drop inside Zone I)
    cv.ortho_rounded(
        [(280, R2_CY + 40), (280, R3_CY - 40)],
        color=arch_svg.TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False,
    )

    # Harmonic-Valley Stack -> TCN Backbone
    cv.bezier((572, R1_CY), (628, R1_CY), color=arch_svg.SLATE, marker="arrow-slate", width=1.9, start_port=True)

    # TCN Backbone -> Offline BiGRU & Causal GRU
    cv.ortho_rounded(
        [(697, R1_CY + 42), (697, R2_CY + 4 - 44)],
        color=arch_svg.CORAL, marker="arrow-coral", width=1.7, dashed="5,3", start_port=True, halo=False,
    )
    cv.ortho_rounded(
        [(831, R1_CY + 42), (831, R2_CY + 4 - 44)],
        color=arch_svg.TEAL_DARK, marker="arrow-teal", width=1.7, dashed="5,3", start_port=True, halo=False,
    )

    # Offline BiGRU & Causal GRU -> Unified Gutter Rail (x=916) -> Pitch & Confidence Heads
    cv.ortho_rounded(
        [(697, R2_CY + 4 + 42), (697, 314), (916, 314), (916, R1_CY), (950, R1_CY)],
        color=arch_svg.SLATE, marker="arrow-slate", width=1.8, radius=10.0, start_port=True,
    )
    cv.ortho_rounded(
        [(831, R2_CY + 4 + 42), (831, 314)],
        color=arch_svg.TEAL_DARK, marker="", width=1.7, dashed="5,3", start_port=True, halo=False,
    )
    cv.junction(831, 314, color=arch_svg.SLATE)
    cv.ortho_rounded(
        [(916, 224), (950, 224)],
        color=arch_svg.SLATE, marker="arrow-slate", width=1.75, start_port=False, halo=True,
    )
    cv.junction(916, 224, color=arch_svg.SLATE)

    # 3-d Scale-Invariant RMS Contrasts -> Confidence Head (routed cleanly along y=342 above the Removed box)
    cv.ortho_rounded(
        [(572, R3_CY - 12), (598, R3_CY - 12), (598, 332), (926, 332), (926, 256), (950, 256)],
        color=arch_svg.TEAL_DARK, marker="arrow-teal", width=1.7, radius=8.0, start_port=True,
    )
    cv.wire_tag(
        758, 332, "3-d Gain-Invariant Rel. RMS",
        fg=arch_svg.TEAL_DARK, bg=arch_svg.WHITE, border=arch_svg.TEAL_BORDER, font_size=8.1,
    )

    # Pitch Head -> Confidence Head (Attn + Neg. Entropy)
    cv.ortho_rounded(
        [(1051, R1_CY + 42), (1051, R2_CY + 4 - 45)],
        color=arch_svg.TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False,
    )
    cv.wire_tag(1106, 179, "Attn / Ent", fg=arch_svg.TEAL_DARK, bg=arch_svg.SLATE_BG, font_size=7.9)

    # Confidence Head -> 100 Hz Output
    cv.ortho_rounded(
        [(1051, R2_CY + 4 + 43), (1051, R3_CY - 40)],
        color=arch_svg.NAVY, marker="arrow-navy", width=1.9, start_port=True, halo=False,
    )

    # Pitch Head -> 100 Hz Output (outer right rail)
    cv.ortho_rounded(
        [(1150, R1_CY), (1164, R1_CY), (1164, R3_CY), (1152, R3_CY)],
        color=arch_svg.NAVY, marker="arrow-navy", width=1.9, radius=9.0, start_port=True, halo_color=arch_svg.SLATE_BG,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    cv.save_all([out_pdf.parent], stem=out_pdf.stem)


# ---------------------------------------------------------------------------
# Figure 2: Controlled Ablation Ladder + Reverb vs Chirp Alignment (HSVC Card Style)
# ---------------------------------------------------------------------------
def make_fig2_ablation_and_lag(data: dict, out_pdf: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.06, 1.0]})
    fig.subplots_adjust(wspace=0.22, bottom=0.20, top=0.88)

    ab = data["ablations"]
    stages = [
        ("A0", "A0\nBase"),
        ("A1", "A1\n+Harm"),
        ("A2", "A2\n+Phase"),
        ("C1", "C1\n+Asym"),
        ("v2_off", "HSPE\n(V2)"),
    ]
    xs = np.arange(len(stages))
    ys = [ab[k]["score"] for k, _ in stages]
    los = [ab[k]["score"] - ab[k]["ci"][0] for k, _ in stages]
    his = [ab[k]["ci"][1] - ab[k]["score"] for k, _ in stages]
    colors = ["#94A3B8", "#64748B", "#475569", "#0284C7", PALETTE["v2_off"]]

    ax1.bar(xs, ys, width=0.52, color=colors, edgecolor="#0F172A", linewidth=0.55, zorder=3)
    ax1.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.85, capsize=2.5, zorder=4)

    pyr = ab["pyramid_v2"]["score"]
    ax1.axhline(pyr, color=PALETTE["rmvpe"], linestyle="--", linewidth=1.0, alpha=0.85, zorder=2,
                label=f"Neg. result: freq. pyramid ({pyr:.3f}, −3.0 pp <10c)")
    ax1.legend(loc="upper left", frameon=False, fontsize=7.0)

    step_keys = [None, "A0_to_A1", "A1_to_A2", "A2_to_C1", "C1_to_v2off"]
    for i, (k, _lbl) in enumerate(stages):
        y_top = ys[i] + his[i] + 0.0018
        if step_keys[i] is not None:
            dpp = data["ablation_deltas"][step_keys[i]]["delta_pp"]
            sig = data["ablation_deltas"][step_keys[i]]["sig_pos"]
            dtxt = (f"+{dpp:.2f}" if dpp >= 0 else f"{dpp:.2f}") + ("*" if sig else "")
            lbl_top = f"{ys[i]:.3f}\n({dtxt})"
        else:
            lbl_top = f"{ys[i]:.3f}\n(ref)"
        ax1.text(i, y_top, lbl_top, ha="center", va="bottom", fontsize=7.1,
                 fontweight="bold" if i == len(stages) - 1 else "normal",
                 color=PALETTE["v2_off"] if (step_keys[i] and data["ablation_deltas"][step_keys[i]]["sig_pos"]) else PALETTE["ink"],
                 linespacing=1.08,
                 bbox=dict(facecolor=PALETTE["card_bg"], edgecolor="none", pad=0.4, alpha=0.88),
                 zorder=5)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in stages], fontsize=7.8)
    ax1.set_ylim(0.785, 0.862)
    ax1.set_ylabel("Macro Pitch F1 @ 50 cents", fontsize=8.1, color=PALETTE["ink"])
    t1 = ax1.text(0.5, 1.035, "Controlled Ablation Ladder (* 95% CI > 0)", transform=ax1.transAxes,
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])

    # Panel (b): Room Pitch F1 vs Chirp Alignment Lag
    ax2.axvspan(0.0, 1.0, color="#EFF6FF", alpha=0.80, zorder=1)
    ax2.axvline(1.0, color=PALETTE["v2_off"], linestyle=":", linewidth=0.9, alpha=0.7, zorder=1)
    ax2.text(0.50, 0.8845, "<1 ms target", ha="center", va="top", fontsize=6.9, color=PALETTE["v2_off"], fontweight="bold")

    pts = [
        ("A0", ab["A0"]["lag"], ab["A0"]["panels"]["room"], "#94A3B8", "o", (-2, -12), False),
        ("A1", ab["A1"]["lag"], ab["A1"]["panels"]["room"], "#64748B", "o", (7, -3), False),
        ("A2", ab["A2"]["lag"], ab["A2"]["panels"]["room"], "#475569", "o", (7, -3), False),
        ("C1 (asym)", ab["C1"]["lag"], ab["C1"]["panels"]["room"], "#0284C7", "s", (6, -15), True),
        ("V2 Pro (no sym)", ab["v2_pro_soup"]["lag"], ab["v2_pro_soup"]["panels"]["room"], "#475569", "s", (-48, 8), False),
        ("V2 Pro+sym15", ab["v2_pro_sym15"]["lag"], ab["v2_pro_sym15"]["panels"]["room"], PALETTE["swift"], "^", (-54, -15), True),
        ("Dual-Phase 160", ab["dual_160"]["lag"], ab["dual_160"]["panels"]["room"], "#64748B", "D", (-48, -28), True),
        ("HSPE V1.1", ab["v11_off"]["lag"], ab["v11_off"]["panels"]["room"], "#64748B", "o", (-14, -15), True),
        ("HSPE (V2)\n(0.96 ms, 3 bands)", ab["v2_off"]["lag"], ab["v2_off"]["panels"]["room"], PALETTE["v2_off"], "*", (-50, -10), True),
        ("SwiftF0", data["main_12"]["SwiftF0"]["lag"], data["main_12"]["SwiftF0"]["panels"]["room"], PALETTE["swift"], "X", (7, -3), False),
        ("AstraF0", data["main_12"]["AstraF0"]["lag"], data["main_12"]["AstraF0"]["panels"]["room"], PALETTE["astra"], "X", (7, 4), False),
        ("RMVPE", data["main_12"]["RMVPE"]["lag"], data["main_12"]["RMVPE"]["panels"]["room"], PALETTE["rmvpe"], "X", (-4, -12), False),
    ]

    for label, x, y, col, mk, (dx, dy), use_leader in pts:
        if x is None:
            continue
        sz = 195 if mk == "*" else (54 if mk in ("D", "s", "^") else 46)
        ax2.scatter([x], [y], s=sz, color=col, marker=mk, zorder=7 if mk == "*" else 4,
                    edgecolors="white", linewidths=0.65)
        ap = dict(arrowstyle="-", color="#94A3B8", lw=0.6) if use_leader else None
        ax2.annotate(
            label, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, fontweight="bold" if label.startswith("HSPE (V2)") else "normal",
            color=col if (label.startswith("HSPE (V2)") or label in ("SwiftF0", "AstraF0", "RMVPE")) else PALETTE["ink"],
            linespacing=1.08,
            arrowprops=ap,
        )

    # Dashed arc illustrating clean-symmetry KL pulling HSPE (V2) below 1 ms across all 3 bands
    if ab["v2_pro_soup"]["lag"] and ab["v2_off"]["lag"]:
        ax2.annotate(
            "",
            xy=(ab["v2_off"]["lag"] + 0.16, ab["v2_off"]["panels"]["room"] + 0.002),
            xytext=(ab["v2_pro_soup"]["lag"] - 0.14, ab["v2_pro_soup"]["panels"]["room"] + 0.0005),
            arrowprops=dict(arrowstyle="->", color=PALETTE["v2_off"], lw=1.15, ls="--", connectionstyle="arc3,rad=0.14"),
            zorder=3,
        )

    ax2.set_xlim(-0.15, 5.10)
    ax2.set_ylim(0.775, 0.888)
    ax2.set_xlabel("Max Anechoic Chirp Lag (ms, lower is better)", fontsize=8.1, color=PALETTE["ink"])
    ax2.set_ylabel("Reverb Panel (room) Pitch F1", fontsize=8.1, color=PALETTE["ink"])
    t2 = ax2.text(0.5, 1.035, "Reverberation Accuracy vs. Chirp Alignment", transform=ax2.transAxes,
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])

    wrap_rounded_cards(fig, [ax1, ax2], [t1, t2])
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Speed-Accuracy Pareto Frontier + 2^3 Acoustic Matrix (Exact HSPE/HSVC Style)
# ---------------------------------------------------------------------------
def make_fig3_pareto_and_conditions(data: dict, out_pdf: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.22, bottom=0.21, top=0.89)

    m12 = data["main_12"]
    v11 = data["v11_refs"]

    # Panel (a): Speed-Accuracy Pareto (exact v1 layout + v2 points)
    ref_x = [v[1] for v in PUBLISHED_V21_REF.values()]
    ref_y = [v[0] for v in PUBLISHED_V21_REF.values()]
    ax1.scatter(ref_x, ref_y, s=30, facecolors="none", edgecolors=PALETTE["harvest"], linewidths=1.0,
                label="Published v2.1 ref (Ryzen 9)", zorder=2)
    ref_offsets = {
        "TorchCREPE": (4, 3), "CREPE": (4, -8), "RAPT": (-24, -10), "HarmoF0": (4, -2),
        "SWIPE": (4, 5), "SPICE": (5, -2), "YAAPT": (-28, 4), "PENN": (5, -2), "BasicPitch": (-42, -9),
    }
    for name, (f1, spd) in PUBLISHED_V21_REF.items():
        dx, dy = ref_offsets.get(name, (4, 2))
        ax1.annotate(name, (spd, f1), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color="#64748B")

    pareto_pts = []
    for name, row in m12.items():
        x, y = row["cpu_xrt"], row["score"]
        if x is None:
            continue
        pareto_pts.append((x, y, name))
        if name == "HSPE v2":
            ax1.scatter([x], [y], s=185, color=PALETTE["v2_off"], marker="*", edgecolors="white", linewidths=0.7,
                        zorder=8, label="HSPE (V2 Offline, 1-core)")
            ax1.annotate(f"HSPE ({y:.3f}, {x:.0f}×)", (x, y), xytext=(-22, 10), textcoords="offset points",
                         fontsize=7.8, fontweight="bold", color=PALETTE["v2_off"])
        elif name == "HSPE-Fast v2":
            ax1.scatter([x], [y], s=78, color=PALETTE["v2_fast"], marker="D", edgecolors="white", linewidths=0.7,
                        zorder=8, label="HSPE-Fast (V2 Causal)")
            ax1.annotate(f"HSPE-Fast ({y:.3f}, {x:.0f}×)", (x, y), xytext=(6, 7), ha="left", textcoords="offset points",
                         fontsize=7.4, fontweight="bold", color=PALETTE["v2_fast_dk"])
        else:
            ax1.scatter([x], [y], s=44, color=PALETTE["praat"], edgecolors="white", linewidths=0.5, zorder=5)
            dx, dy, ha = 5, 2, "left"
            if name == "SwiftF0":
                dx, dy, ha = -7, 5, "right"
            elif name == "FCPE":
                dx, dy = 5, -4
            elif name == "AstraF0":
                dx, dy = 6, -4
            elif name == "SHS":
                dx, dy = 6, 4
            elif name == "Praat":
                dx, dy, ha = -6, 1, "right"
            elif name == "DIO":
                dx, dy = 5, -3
            ax1.annotate(name, (x, y), xytext=(dx, dy), ha=ha, textcoords="offset points", fontsize=7.2, color=PALETTE["ink"])

    for k, col in [("HSPE v1.1", PALETTE["v11_off"]), ("HSPE-Fast v1.1", PALETTE["v11_fast"])]:
        r = v11[k]
        if r["cpu_xrt"]:
            ax1.scatter([r["cpu_xrt"]], [r["score"]], s=26, facecolors="none", edgecolors=col, linewidths=0.95, zorder=6)

    pts_sorted = sorted(pareto_pts, key=lambda t: t[0], reverse=True)
    frontier, best_y = [], -1.0
    for x, y, _ in pts_sorted:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    frontier.sort(key=lambda t: t[0])
    if len(frontier) >= 2:
        ax1.plot([p[0] for p in frontier], [p[1] for p in frontier], color=PALETTE["v2_off"],
                 linestyle="--", linewidth=1.2, alpha=0.65, label="Local Pareto frontier", zorder=3)

    ax1.scatter([], [], s=44, color=PALETTE["praat"], edgecolors="white", linewidths=0.5, label="Local baselines (1-core)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.25, 13000)
    ax1.set_ylim(0.48, 0.892)
    ax1.set_xlabel("Single-Core CPU Speed (× Real Time, log scale)", fontsize=8.1, color=PALETTE["ink"])
    ax1.set_ylabel("Macro Pitch F1 @ 50 cents", fontsize=8.1, color=PALETTE["ink"])
    t1 = ax1.text(0.5, 1.035, "Speed vs. Pitch Accuracy Pareto Frontier", transform=ax1.transAxes,
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])
    ax1.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.4)

    # Panel (b): 2^3 Acoustic Degradation Matrix (exact HSPE v1 styling)
    cond_keys = ["identity", "level", "mic", "room", "room_mic", "scene", "scene_mic", "scene_room", "scene_room_mic"]
    short_lbls = ["clean", "level", "mic", "room", "r+m", "scene", "s+m", "s+r", "s+r+m"]
    cx = np.arange(len(cond_keys))

    series = [
        ("HSPE (V2)", m12["HSPE v2"], PALETTE["v2_off"], "-", "o", 2.2, 5.0),
        ("HSPE-Fast (V2)", m12["HSPE-Fast v2"], PALETTE["v2_fast"], "-", "D", 2.1, 4.8),
        ("AstraF0", m12["AstraF0"], PALETTE["astra"], "-", "p", 1.35, 4.2),
        ("SwiftF0", m12["SwiftF0"], PALETTE["swift"], "-", "s", 1.35, 4.2),
        ("RMVPE", m12["RMVPE"], PALETTE["rmvpe"], "-", "^", 1.35, 4.2),
        ("FCPE", m12["FCPE"], PALETTE["fcpe"], "-", "v", 1.35, 4.2),
        ("PESTO", m12["PESTO"], PALETTE["pesto"], "-", "P", 1.35, 4.2),
        ("Praat", m12["Praat"], PALETTE["praat"], "-", "x", 1.35, 4.2),
        ("Harvest", m12["Harvest"], PALETTE["harvest"], "-", "+", 1.35, 4.4),
    ]
    for label, row, col, ls, mk, lw, ms in series:
        vals = [row["clean"] if ck == "identity" else row["panels"][ck] for ck in cond_keys]
        ax2.plot(cx, vals, label=label, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                 zorder=5 if "HSPE" in label else 3)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(short_lbls, rotation=22, ha="right", fontsize=7.9)
    ax2.set_ylim(0.36, 0.99)
    ax2.set_ylabel("Macro Pitch F1 @ 50 cents", fontsize=8.1, color=PALETTE["ink"])
    ax2.set_xlabel("Acoustic Degradation Panel (10-Corpus Macro Average)", fontsize=8.1, color=PALETTE["ink"])
    t2 = ax2.text(0.5, 1.035, "Acoustic Robustness Across the 2³ Matrix", transform=ax2.transAxes,
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])
    ax2.legend(ncol=2, loc="lower left", frameon=False, fontsize=7.0, handlelength=1.5)

    wrap_rounded_cards(fig, [ax1, ax2], [t1, t2])
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Zero-Shot MIR-1K Curves + Subharmonic Roughness vs Vocal Fry (HSVC Card Style)
# ---------------------------------------------------------------------------
def make_fig4_mir1k_and_roughness(data: dict, out_pdf: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.15), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.05]})
    fig.subplots_adjust(wspace=0.22, bottom=0.19, top=0.88)

    mir = data["mir1k"]
    snrs = ["clean", "mix_+10dB", "mix_+5dB", "mix_0dB"]
    snr_labels = ["Clean", "+10 dB", "+5 dB", "0 dB"]
    mx = np.arange(len(snrs))

    curves = [
        ("HSPE (V2, zero-shot)", mir["HSPE v2"], PALETTE["v2_off"], "-", "o", 2.2),
        ("HSPE-Fast (V2, zero-shot)", mir["HSPE-Fast v2"], PALETTE["v2_fast"], "-", "D", 2.0),
        ("HSPE V1.1 (zero-shot)", mir["HSPE v1.1"], PALETTE["v11_off"], ":", ".", 1.3),
        ("SwiftF0 (zero-shot)", mir["SwiftF0"], PALETTE["swift"], "--", "s", 1.4),
        ("FCPE (zero-shot)", mir["FCPE"], PALETTE["fcpe"], "--", "^", 1.4),
        ("RMVPE (in-domain)", mir["RMVPE"], PALETTE["rmvpe"], "-.", "v", 1.3),
        ("AstraF0 (5kh + ens.)", mir["AstraF0"], PALETTE["astra"], "-.", "p", 1.3),
    ]
    for label, row, col, ls, mk, lw in curves:
        vals = [row[k] for k in snrs]
        ax1.plot(mx, vals, label=label, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5,
                 zorder=5 if "(V2" in label else 3)

    ax1.set_xticks(mx)
    ax1.set_xticklabels(snr_labels, fontsize=7.9)
    ax1.set_ylim(0.58, 0.995)
    ax1.set_xlabel("MIR-1K Accompaniment SNR (1,000 clips)", fontsize=8.1, color=PALETTE["ink"])
    ax1.set_ylabel("Pitch F1 @ 50 cents (θ = 0.50)", fontsize=8.1, color=PALETTE["ink"])
    t1 = ax1.text(0.5, 1.035, "Zero-Shot Singing Transfer on MIR-1K", transform=ax1.transAxes,
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])
    ax1.legend(loc="lower left", frameon=False, fontsize=6.9, handlelength=1.6)

    # Panel (b): Simulated subharmonic drop vs Natural VocalSet vocal_fry deficit
    r = data["roughness"]
    models = ["HSPE V1.0", "HSPE V1.1", "HSPE (V2)", "Fast (V2)"]
    keys = ["v10_off", "v11_off", "v2_off", "v2_fast"]
    gx = np.arange(len(models))
    w = 0.26

    p3_drops = [r[k]["p3_hiF0_s3"] for k in keys]
    p2_drops = [r[k]["p2_m025_s2"] for k in keys]
    fry_err = [(1.0 - r[k]["vocal_fry"]) * 100.0 for k in keys]

    ax2.bar(gx - w, p3_drops, width=w * 0.90, color=PALETTE["v2_off"], edgecolor="#0F172A", linewidth=0.45,
            label="Sim. f0/3 drop (high F0)", zorder=3)
    ax2.bar(gx, p2_drops, width=w * 0.90, color=PALETTE["astra"], edgecolor="#0F172A", linewidth=0.45,
            label="Sim. f0/2 drop (−18 dB)", zorder=3)
    ax2.bar(gx + w, fry_err, width=w * 0.90, color=PALETTE["swift"], edgecolor="#0F172A", linewidth=0.45,
            label="Natural vocal fry deficit (1 − F1)", zorder=3)

    for i in range(len(models)):
        y0 = p3_drops[i] + 1.2
        y1 = p2_drops[i] + 1.2
        if abs(y0 - y1) < 4.5:
            y0 += 3.5
        x1_nudge = 0.045 if i == 0 else 0.0
        ax2.text(gx[i] - w, y0, f"{p3_drops[i]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=PALETTE["ink"])
        ax2.text(gx[i] + x1_nudge, y1, f"{p2_drops[i]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=PALETTE["ink"])
        ax2.text(gx[i] + w, fry_err[i] + 1.2, f"{fry_err[i]:.1f}%", ha="center", va="bottom", fontsize=6.7, color="#B44B00")

    ax2.set_xticks(gx)
    ax2.set_xticklabels(models, fontsize=7.9)
    ax2.set_ylim(0, 86)
    ax2.set_xlabel("Model Checkpoint", fontsize=8.1, color=PALETTE["ink"])
    ax2.set_ylabel("Drop / Deficit Rate (%, lower better)", fontsize=8.1, color=PALETTE["ink"])
    t2 = ax2.text(0.5, 1.035, "Subharmonic Roughness vs. Natural Vocal Fry", transform=ax2.transAxes,
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])
    ax2.legend(loc="upper right", frameon=False, fontsize=6.9)

    wrap_rounded_cards(fig, [ax1, ax2], [t1, t2])
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX Table & Macro Emitters
# ---------------------------------------------------------------------------
def write_tables_and_macros(data: dict, gen_dir: Path, is_draft: bool) -> None:
    gen_dir.mkdir(parents=True, exist_ok=True)

    m12 = data["main_12"]
    v11 = data["v11_refs"]
    ab = data["ablations"]
    mir = data["mir1k"]
    rgh = data["roughness"]
    off_m = data["v2_off_meta"]
    fst_m = data["v2_fast_meta"]
    off = m12["HSPE v2"]
    fst = m12["HSPE-Fast v2"]
    st = data["stream_v2"]

    # 1. metrics.tex
    def macro(name: str, val: str) -> str:
        assert name.isascii() and name.isalpha(), f"TeX macro name must be pure ASCII letters: {name}"
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    v2_vs_v11 = data["paired_14"]["v2off_vs_v11off"]
    v2_vs_astra = data["paired_14"]["v2off_vs_astra"]
    v2_vs_swift = data["paired_14"]["v2off_vs_swift"]
    v2_vs_rmvpe = data["paired_14"]["v2off_vs_rmvpe"]
    f2_vs_f11 = data["paired_14"]["v2fast_vs_v11fast"]
    f2_vs_astra = data["paired_14"]["v2fast_vs_astra"]
    f2_vs_swift = data["paired_14"]["v2fast_vs_swift"]
    f2_vs_rmvpe = data["paired_14"]["v2fast_vs_rmvpe"]

    def ci_str(d: dict) -> str:
        lo, hi = d["ci_pp"]
        lo_s = f"+{lo:.2f}" if lo >= 0 else f"$-${abs(lo):.2f}"
        hi_s = f"+{hi:.2f}" if hi >= 0 else f"$-${abs(hi):.2f}"
        return f"[{lo_s}, {hi_s}]"

    def delta_str(d: dict) -> str:
        v = d["delta_pp"]
        return f"+{v:.2f}" if v >= 0 else f"$-${abs(v):.2f}"

    def sci_tex(val: float) -> str:
        if val == 0.0:
            return "0"
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0 ** exp)
        return f"${mant:.2f} \\times 10^{{{exp}}}$"

    def signed_pp(val: float) -> str:
        return f"+{val:.2f}" if val >= 0 else f"$-${abs(val):.2f}"

    def signed_pp1(val: float) -> str:
        return f"+{val:.1f}" if val >= 0 else f"$-${abs(val):.1f}"

    off_def_gap = (off["score"] - off["default_05"]) * 100.0
    room_leads = [(off["panels"]["room"] - m12[b]["panels"]["room"]) * 100.0 for b in ("AstraF0", "SwiftF0", "RMVPE")]
    srm_leads = [(off["panels"]["scene_room_mic"] - m12[b]["panels"]["scene_room_mic"]) * 100.0 for b in ("AstraF0", "SwiftF0", "RMVPE")]
    fst_vs_sw_spd = fst["cpu_xrt"] / m12["SwiftF0"]["cpu_xrt"]
    fst_vs_rm_spd = fst["cpu_xrt"] / m12["RMVPE"]["cpu_xrt"]

    off_mir_vs_sw = (mir["HSPE v2"]["macro"] - mir["SwiftF0"]["macro"]) * 100.0
    off_mir0_vs_sw = (mir["HSPE v2"]["mix_0dB"] - mir["SwiftF0"]["mix_0dB"]) * 100.0
    off_mir_vs_fc = (mir["HSPE v2"]["macro"] - mir["FCPE"]["macro"]) * 100.0
    off_mir0_vs_fc = (mir["HSPE v2"]["mix_0dB"] - mir["FCPE"]["mix_0dB"]) * 100.0
    off_mir_vs_c1 = (mir["HSPE v2"]["macro"] - ab["C1"]["mir1k"]) * 100.0
    fst_mir_vs_v11 = (mir["HSPE-Fast v2"]["macro"] - mir["HSPE-Fast v1.1"]["macro"]) * 100.0
    fst_mir0_vs_v11 = (mir["HSPE-Fast v2"]["mix_0dB"] - mir["HSPE-Fast v1.1"]["mix_0dB"]) * 100.0
    mir_gap_astra = (mir["AstraF0"]["macro"] - mir["HSPE v2"]["macro"]) * 100.0
    mir_gap_rmvpe = (mir["RMVPE"]["macro"] - mir["HSPE v2"]["macro"]) * 100.0
    fst_fry_delta = (rgh["v2_fast"]["vocal_fry"] - rgh["v11_fast"]["vocal_fry"]) * 100.0

    lines = [
        "% Auto-generated by scripts/make_v2_paper_assets.py -- do not hand-edit",
        macro("vtwoDraftNote", "PROVISIONAL DRAFT (final v2 training in progress)" if is_draft else ""),
        macro("vtwoOffFOne", f"{off['score']:.4f}"),
        macro("vtwoOffCILo", f"{off['ci'][0]:.4f}"),
        macro("vtwoOffCIHi", f"{off['ci'][1]:.4f}"),
        macro("vtwoOffDef", f"{off['default_05']:.4f}"),
        macro("vtwoOffDefGap", f"{off_def_gap:.2f}"),
        macro("vtwoOffVoic", f"{off['voicing_f1']:.4f}"),
        macro("vtwoOffClean", f"{off['clean']:.4f}"),
        macro("vtwoOffLevel", f"{off['panels']['level']:.4f}"),
        macro("vtwoOffRoom", f"{off['panels']['room']:.4f}"),
        macro("vtwoOffRoomVsMin", f"+{min(room_leads):.1f}"),
        macro("vtwoOffRoomVsMax", f"+{max(room_leads):.1f}"),
        macro("vtwoOffSRM", f"{off['panels']['scene_room_mic']:.4f}"),
        macro("vtwoOffSRMVsMin", f"+{min(srm_leads):.1f}"),
        macro("vtwoOffSRMVsMax", f"+{max(srm_leads):.1f}"),
        macro("vtwoOffTenC", f"{off['rungs']['<10c']*100:.1f}\\%"),
        macro("vtwoOffTwentyFiveC", f"{off['rungs']['<25c']*100:.1f}\\%"),
        macro("vtwoOffOctUp", f"{off['oct_up']*100:.2f}\\%"),
        macro("vtwoOffOctDn", f"{off['oct_down']*100:.2f}\\%"),
        macro("vtwoOffDom", f"{off['beats']}--{off['loses_to']}--{off['undetermined']}"),
        macro("vtwoOffSpeed", f"{off['cpu_xrt']:.1f}"),
        macro("vtwoOffSpeedSD", f"{off['cpu_sd']:.1f}"),
        macro("vtwoOffMB", f"{off_m['onnx_bytes']/1e6:.2f}"),
        macro("vtwoOffParamsM", f"{off_m['params']/1e6:.2f}"),
        macro("vtwoOffParamsK", f"{off_m['params']:,}"),
        macro("vtwoOffLag", f"{off['lag']:.2f}"),
        macro("vtwoOffBassLag", f"{abs(off['bands'][0]):.2f}" if off["bands"][0] is not None else "---"),
        macro("vtwoOffMidLag", f"{abs(off['bands'][1]):.2f}" if off["bands"][1] is not None else "---"),
        macro("vtwoOffHighLag", f"{abs(off['bands'][2]):.2f}" if off["bands"][2] is not None else "---"),
        macro("dualLag", f"{ab['dual_160']['lag']:.2f}"),
        macro("dualMidLag", f"{abs(ab['dual_160']['bands'][1]):.2f}"),
        macro("dualHighLag", f"{abs(ab['dual_160']['bands'][2]):.2f}"),
        macro("dualFOne", f"{ab['dual_160']['score']:.4f}"),
        macro("dualMir", f"{ab['dual_160']['mir1k']:.4f}"),
        macro("dualDelta", delta_str(data["ablation_deltas"]["v2off_to_dual160"])),
        macro("dualCI", ci_str(data["ablation_deltas"]["v2off_to_dual160"])),
        macro("vtwoOffBands", str(off["n_bands"])),
        macro("vtwoOffOnnxErr", f"{off_m['max_pitch_err_cents']:.4f}"),
        macro("vtwoOffMir", f"{mir['HSPE v2']['macro']:.4f}"),
        macro("vtwoOffMirZero", f"{mir['HSPE v2']['mix_0dB']:.4f}"),
        macro("vtwoOffMirVsSwift", signed_pp1(off_mir_vs_sw)),
        macro("vtwoOffMirZeroVsSwift", signed_pp1(off_mir0_vs_sw)),
        macro("vtwoOffMirVsFcpe", signed_pp1(off_mir_vs_fc)),
        macro("vtwoOffMirZeroVsFcpe", signed_pp1(off_mir0_vs_fc)),
        macro("vtwoOffMirVsCOne", signed_pp(off_mir_vs_c1)),
        macro("vtwoOffMirGapLow", f"{min(mir_gap_astra, mir_gap_rmvpe):.1f}"),
        macro("vtwoOffMirGapHigh", f"{max(mir_gap_astra, mir_gap_rmvpe):.1f}"),
        macro("vtwoOffOsfgId", f"{off['osfg_identity']:.4f}"),
        macro("vtwoOffOsfgLv", f"{off['osfg_level']:.4f}"),
        macro("vtwoOffVsVoneDelta", delta_str(v2_vs_v11)),
        macro("vtwoOffVsVoneCI", ci_str(v2_vs_v11)),
        macro("vtwoOffVsAstraDelta", delta_str(v2_vs_astra)),
        macro("vtwoOffVsAstraCI", ci_str(v2_vs_astra)),
        macro("vtwoOffVsSwiftDelta", delta_str(v2_vs_swift)),
        macro("vtwoOffVsSwiftCI", ci_str(v2_vs_swift)),
        macro("vtwoOffVsRmvpeDelta", delta_str(v2_vs_rmvpe)),
        macro("vtwoOffVsRmvpeCI", ci_str(v2_vs_rmvpe)),
        # Fast v2
        macro("vtwoFastFOne", f"{fst['score']:.4f}"),
        macro("vtwoFastCILo", f"{fst['ci'][0]:.4f}"),
        macro("vtwoFastCIHi", f"{fst['ci'][1]:.4f}"),
        macro("vtwoFastDef", f"{fst['default_05']:.4f}"),
        macro("vtwoFastVoic", f"{fst['voicing_f1']:.4f}"),
        macro("vtwoFastClean", f"{fst['clean']:.4f}"),
        macro("vtwoFastRoom", f"{fst['panels']['room']:.4f}"),
        macro("vtwoFastSRM", f"{fst['panels']['scene_room_mic']:.4f}"),
        macro("vtwoFastTenC", f"{fst['rungs']['<10c']*100:.1f}\\%"),
        macro("vtwoFastDom", f"{fst['beats']}--{fst['loses_to']}--{fst['undetermined']}"),
        macro("vtwoFastSpeed", f"{fst['cpu_xrt']:.1f}"),
        macro("vtwoFastSpeedSD", f"{fst['cpu_sd']:.1f}"),
        macro("vtwoFastVsSwiftSpd", f"{fst_vs_sw_spd:.1f}"),
        macro("vtwoFastVsRmvpeSpd", f"{fst_vs_rm_spd:.0f}"),
        macro("vtwoFastMB", f"{fst_m['onnx_bytes']/1e6:.2f}"),
        macro("vtwoFastParamsK", f"{fst_m['params']:,}"),
        macro("vtwoFastLag", f"{fst['lag']:.2f}"),
        macro("vtwoFastOnnxErr", f"{fst_m['max_pitch_err_cents']:.4f}"),
        macro("vtwoFastMir", f"{mir['HSPE-Fast v2']['macro']:.4f}"),
        macro("vtwoFastMirZero", f"{mir['HSPE-Fast v2']['mix_0dB']:.4f}"),
        macro("vtwoFastMirVsVone", signed_pp(fst_mir_vs_v11)),
        macro("vtwoFastMirZeroVsVone", signed_pp(fst_mir0_vs_v11)),
        macro("vtwoFastVsVoneDelta", delta_str(f2_vs_f11)),
        macro("vtwoFastVsVoneCI", ci_str(f2_vs_f11)),
        macro("vtwoFastVsAstraDelta", delta_str(f2_vs_astra)),
        macro("vtwoFastVsAstraCI", ci_str(f2_vs_astra)),
        macro("vtwoFastVsSwiftDelta", delta_str(f2_vs_swift)),
        macro("vtwoFastVsSwiftCI", ci_str(f2_vs_swift)),
        macro("vtwoFastVsRmvpeDelta", delta_str(f2_vs_rmvpe)),
        macro("vtwoFastVsRmvpeCI", ci_str(f2_vs_rmvpe)),
        macro("vtwoFastStreamFrames", f"{st['frames']:,}"),
        macro("vtwoFastStreamVoicDiff", str(st["voiced_disagreements"])),
        macro("vtwoFastStreamPitchDiff", str(st["voiced_pitch_differences_gt_50c"])),
        macro("vtwoFastStreamConfGap", sci_tex(float(st["max_confidence_gap"]))),
        macro("vtwoFastStreamPNineFive", f"{st['push_p95_ms']:.2f}"),
        # Key ablation deltas
        macro("ablHarmDelta", delta_str(data["ablation_deltas"]["A0_to_A1"])),
        macro("ablHarmCI", ci_str(data["ablation_deltas"]["A0_to_A1"])),
        macro("ablPhaseDelta", delta_str(data["ablation_deltas"]["A1_to_A2"])),
        macro("ablPhaseCI", ci_str(data["ablation_deltas"]["A1_to_A2"])),
        macro("ablAsymDelta", delta_str(data["ablation_deltas"]["A2_to_C1"])),
        macro("ablAsymCI", ci_str(data["ablation_deltas"]["A2_to_C1"])),
        macro("ablMultiDelta", delta_str(data["ablation_deltas"]["C1_to_v2off"])),
        macro("ablMultiCI", ci_str(data["ablation_deltas"]["C1_to_v2off"])),
        # Roughness / natural
        macro("vtwoOffStressPThree", f"{rgh['v2_off']['p3_hiF0_s3']:.2f}\\%"),
        macro("vtwoFastStressPThree", f"{rgh['v2_fast']['p3_hiF0_s3']:.2f}\\%"),
        macro("vtwoOffVocalFry", f"{rgh['v2_off']['vocal_fry']:.4f}"),
        macro("vtwoOffPhar", f"{rgh['v2_off']['Pharyngeal']:.4f}"),
        macro("vtwoFastVocalFry", f"{rgh['v2_fast']['vocal_fry']:.4f}"),
        macro("vtwoFastFryDelta", signed_pp(fst_fry_delta)),
        macro("voneZeroVocalFry", f"{rgh['v10_off']['vocal_fry']:.4f}"),
        macro("voneOneVocalFry", f"{rgh['v11_off']['vocal_fry']:.4f}"),
    ]
    (gen_dir / "metrics.tex").write_text("\n".join(lines) + "\n")

    # 2. table_ablation.tex
    ab_rows = [
        ("A0 (Minimal)", "1-STFT log-mag, SymSplitBiGRU, minimal conf", ab["A0"], None, "ref"),
        ("A1 (+Harmonic)", "+ exact harmonic--valley slicing ($F$: $286\\to 219$)", ab["A1"], data["ablation_deltas"]["A0_to_A1"], None),
        ("A2 (+Phase/IFD)", "+ rotated phase coherence/IFD ($+160$ params)", ab["A2"], data["ablation_deltas"]["A1_to_A2"], None),
        ("C1 (+Asym. GRU)", "unconstrained 2L-128 BiGRU on pitch", ab["C1"], data["ablation_deltas"]["A2_to_C1"], None),
        ("\\textbf{HSPE (V2)}", "+ 3-STFT, $C=24$, clean sym.\\ KL ($\\lambda=0.50$)", ab["v2_off"], data["ablation_deltas"]["C1_to_v2off"], None),
    ]
    neg_rows = [
        ("Pyramid V2", "2$\\times$ freq.\\ downsampling U-Net (vs.\\ C1)", ab["pyramid_v2"], data["ablation_deltas"]["C1_to_pyramid"], None),
        ("Dual-Phase 160", "+ 120\\,ms phase, 160-BiGRU, post-oct (vs.\\ V2)", ab["dual_160"], data["ablation_deltas"]["v2off_to_dual160"], None),
        ("V2 Pro (no sym.)", "Dual-Phase 160 without clean sym.\\ KL (vs.\\ V2)", ab["v2_pro_soup"], data["ablation_deltas"]["v2off_to_v2pro"], None),
    ]

    def fmt_ab_row(name: str, desc: str, row: dict, delta_d: Optional[dict], ref_lbl: Optional[str], bold: bool = False) -> str:
        sc = f"\\textbf{{{row['score']:.4f}}}" if bold else f"{row['score']:.4f}"
        if delta_d is not None:
            dstr = fmt_pp_delta(delta_d["delta_pp"], delta_d["ci_pp"], bold_sig=True)
        else:
            dstr = ref_lbl or "---"
        rm = f"{row['panels']['room']:.4f}"
        srm = f"{row['panels']['scene_room_mic']:.4f}"
        tc = f"{row['rungs']['<10c']*100:.1f}\\%"
        mr = f"{row['mir1k']:.4f}" if row["mir1k"] is not None else "---"
        lg = f"{row['lag']:.2f}" if row["lag"] is not None else "---"
        if name == "Dual-Phase 160" and row.get("n_bands") == 3 and row["lag"] is not None and row["lag"] > 1.5:
            lg = f"{lg}$^\\dagger$"
        sz = f"{row['onnx_mb']:.2f}" if row["onnx_mb"] is not None else "---"
        sp = f"{row['cpu_xrt']:.1f}" if row["cpu_xrt"] is not None else "---"
        return f"{name} & {desc} & {sc} & {dstr} & {rm} & {srm} & {tc} & {mr} & {lg} & {sz} & {sp} \\\\"

    t_ab = [
        "\\begin{tabular}{@{}llrrrrrrrrr@{}}",
        "\\toprule",
        "Stage & Change & Pitch F1\\,$\\uparrow$ & Paired $\\Delta$ (pp) [95\\% CI] & Room\\,$\\uparrow$ & S+R+M\\,$\\uparrow$ & $<$10c\\,$\\uparrow$ & MIR-1K\\,$\\uparrow$ & Lag\\,$\\downarrow$ & MB\\,$\\downarrow$ & $\\times$RT\\,$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for i, (nm, desc, row, dd, rl) in enumerate(ab_rows):
        if i > 0:
            t_ab.append("\\rowdiv")
        if i == len(ab_rows) - 1:
            t_ab.append("\\rowcolor{hspeblue!6}")
        t_ab.append(fmt_ab_row(nm, desc, row, dd, rl, bold=(i == len(ab_rows) - 1)))
    t_ab.append("\\midrule")
    t_ab.append("\\multicolumn{11}{@{}l}{\\textit{Contrastive and negative architectural experiments}} \\\\")
    for i, (nm, desc, row, dd, _rl) in enumerate(neg_rows):
        if i > 0:
            t_ab.append("\\rowdiv")
        t_ab.append(fmt_ab_row(nm, desc, row, dd, None, bold=False))
    t_ab.append("\\bottomrule")
    t_ab.append("\\end{tabular}")
    (gen_dir / "table_ablation.tex").write_text("\n".join(t_ab) + "\n")

    # 3. table_main.tex (12 local trackers + v1.1 reference sub-block)
    order_12 = sorted(m12.keys(), key=lambda k: m12[k]["score"], reverse=True)
    best_clean = max(m12[k]["clean"] for k in order_12)
    best_voic = max(m12[k]["voicing_f1"] for k in order_12)
    best_room = max(m12[k]["panels"]["room"] for k in order_12)
    best_srm = max(m12[k]["panels"]["scene_room_mic"] for k in order_12)
    best_10c = max(m12[k]["rungs"]["<10c"] for k in order_12)
    best_spd = max(m12[k]["cpu_xrt"] for k in order_12 if m12[k]["cpu_xrt"] is not None)
    best_lag = min(m12[k]["lag"] for k in order_12 if m12[k]["lag"] is not None)

    cites = {
        "AstraF0": "~\\citep{kdaip2026astraf0}",
        "SwiftF0": "~\\citep{nieradzik2025swiftf0}",
        "RMVPE": "~\\citep{wei2023rmvpe}",
        "FCPE": "~\\citep{luo2025fcpe}",
        "PESTO": "~\\citep{riou2023pesto}",
        "SHS": "~\\citep{hermes1988shs}",
        "Praat": "~\\citep{boersma1993praat}",
        "Harvest": "~\\citep{morise2017harvest}",
        "DIO": "~\\citep{morise2016world}",
        "pYIN": "~\\citep{mauch2014pyin}",
    }

    display_names = {
        "HSPE v2": "HSPE (V2)",
        "HSPE-Fast v2": "HSPE-Fast (V2)",
        "HSPE v1.1": "HSPE V1.1",
        "HSPE-Fast v1.1": "HSPE-Fast V1.1",
    }

    def fmt_main_row(name: str, row: dict, is_hspe_v2: bool = False, show_dom: bool = True) -> str:
        shown = display_names.get(name, name)
        disp = f"\\textbf{{{shown}}}" if is_hspe_v2 else f"{shown}{cites.get(name, '')}"
        sc_txt = f"{row['score']:.4f}"
        if name == order_12[0]:
            sc_txt = f"\\textbf{{{sc_txt}}}"
        ci_txt = f"[{row['ci'][0]:.3f}, {row['ci'][1]:.3f}]"
        def_txt = f"{row['default_05']:.4f}"
        voic_txt = f"\\textbf{{{row['voicing_f1']:.4f}}}" if abs(row["voicing_f1"] - best_voic) < 1e-6 else f"{row['voicing_f1']:.4f}"
        cln_txt = f"\\textbf{{{row['clean']:.4f}}}" if abs(row["clean"] - best_clean) < 1e-6 else f"{row['clean']:.4f}"
        rm_txt = f"\\textbf{{{row['panels']['room']:.4f}}}" if abs(row["panels"]["room"] - best_room) < 1e-6 else f"{row['panels']['room']:.4f}"
        srm_txt = f"\\textbf{{{row['panels']['scene_room_mic']:.4f}}}" if abs(row["panels"]["scene_room_mic"] - best_srm) < 1e-6 else f"{row['panels']['scene_room_mic']:.4f}"
        tc_txt = f"\\textbf{{{row['rungs']['<10c']*100:.1f}\\%}}" if abs(row["rungs"]["<10c"] - best_10c) < 1e-6 else f"{row['rungs']['<10c']*100:.1f}\\%"
        oct_txt = f"{row['oct_up']*100:.2f}/{row['oct_down']*100:.2f}"
        lg_txt = "---" if row["lag"] is None else (f"\\textbf{{{row['lag']:.2f}}}" if abs(row["lag"] - best_lag) < 1e-6 else f"{row['lag']:.2f}")
        spd_txt = "---" if row["cpu_xrt"] is None else (f"\\textbf{{{row['cpu_xrt']:.1f}}}" if abs(row["cpu_xrt"] - best_spd) < 1e-6 else f"{row['cpu_xrt']:.1f}")
        dom_txt = f"{row['beats']}--{row['loses_to']}--{row['undetermined']}" if show_dom else "---"
        if show_dom and row["beats"] == 11:
            dom_txt = f"\\textbf{{{dom_txt}}}"
        return f"{disp} & {sc_txt} {ci_txt} & {def_txt} & {voic_txt} & {cln_txt} & {rm_txt} & {srm_txt} & {tc_txt} & {oct_txt} & {lg_txt} & {spd_txt} & {dom_txt} \\\\"

    t_main = [
        "\\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        "\\toprule",
        "Tracker & Pitch F1@50c\\,$\\uparrow$ [95\\% CI] & Def@0.5\\,$\\uparrow$ & Voic.\\,$\\uparrow$ & Clean\\,$\\uparrow$ & Room\\,$\\uparrow$ & S+R+M\\,$\\uparrow$ & $<$10c\\,$\\uparrow$ & Oct\\,$\\downarrow$ (\\%) & Lag\\,$\\downarrow$ & $\\times$RT\\,$\\uparrow$ & W--L--U \\\\",
        "\\midrule",
    ]
    neural_set = {"HSPE v2", "HSPE-Fast v2", "AstraF0", "SwiftF0", "RMVPE", "FCPE", "PESTO"}
    inserted_dsp_rule = False
    for idx_r, name in enumerate(order_12):
        if (name not in neural_set) and not inserted_dsp_rule:
            t_main.append("\\midrule")
            inserted_dsp_rule = True
        elif idx_r > 0 and not ((name not in neural_set) and not inserted_dsp_rule):
            if idx_r > 0 and (order_12[idx_r - 1] in neural_set) == (name in neural_set):
                t_main.append("\\rowdiv")
        if name in ("HSPE v2", "HSPE-Fast v2"):
            t_main.append("\\rowcolor{hspeblue!6}")
        t_main.append(fmt_main_row(name, m12[name], is_hspe_v2=(name in ("HSPE v2", "HSPE-Fast v2"))))
    t_main.append("\\midrule")
    t_main.append("\\multicolumn{12}{@{}l}{\\textit{Prior HSPE V1 release checkpoints (V1.1, same evaluation cells, excluded from 12-tracker W--L--U)}} \\\\")
    for i, name in enumerate(("HSPE v1.1", "HSPE-Fast v1.1")):
        if i > 0:
            t_main.append("\\rowdiv")
        t_main.append(fmt_main_row(name, v11[name], is_hspe_v2=False, show_dom=False))
    t_main.append("\\bottomrule")
    t_main.append("\\end{tabular}")
    (gen_dir / "table_main.tex").write_text("\n".join(t_main) + "\n")

    # 4. table_mir1k.tex
    zs_order = ["HSPE v2", "HSPE v1.1", "HSPE-Fast v2", "HSPE-Fast v1.1", "SwiftF0", "FCPE", "Harvest", "Praat"]
    indom_order = ["RMVPE", "AstraF0", "PESTO"]
    zs_best_macro = max(mir[k]["macro"] for k in zs_order)
    zs_best_clean = max(mir[k]["clean"] for k in zs_order)
    zs_best_10 = max(mir[k]["mix_+10dB"] for k in zs_order)
    zs_best_5 = max(mir[k]["mix_+5dB"] for k in zs_order)
    zs_best_0 = max(mir[k]["mix_0dB"] for k in zs_order)

    exp_labels = {
        "HSPE v2": "Zero-shot (60\\,h)",
        "HSPE v1.1": "Zero-shot (60\\,h)",
        "HSPE-Fast v2": "Zero-shot (60\\,h)",
        "HSPE-Fast v1.1": "Zero-shot (60\\,h)",
        "SwiftF0": "Zero-shot",
        "FCPE": "Zero-shot",
        "Harvest": "Zero-shot (DSP)",
        "Praat": "Zero-shot (DSP)",
        "RMVPE": "In-domain (MIR-1K)",
        "AstraF0": "5,000\\,h + RMVPE ens.",
        "PESTO": "In-domain (MIR-1K)",
    }

    def fmt_mir_row(k: str, is_zs: bool) -> str:
        row = mir[k]
        shown = display_names.get(k, k)
        disp = f"\\textbf{{{shown}}}" if k in ("HSPE v2", "HSPE-Fast v2") else f"{shown}{cites.get(k, '')}"
        def b(val, ref):
            return f"\\textbf{{{val:.4f}}}" if (is_zs and abs(val - ref) < 1e-6) else f"{val:.4f}"
        ci_s = f"[{row['ci'][0]:.3f}, {row['ci'][1]:.3f}]" if row.get("ci") else ""
        voic_s = f"{row['voicing_f1']:.4f}" if row.get("voicing_f1") is not None else "---"
        rpa10_s = f"{row['rpa_10c']:.4f}" if row.get("rpa_10c") is not None else "---"
        oct_s = f"{row['octave_err_pct']:.2f}\\%" if row.get("octave_err_pct") is not None else "---"
        return f"{disp} & {exp_labels[k]} & {b(row['clean'], zs_best_clean)} & {b(row['mix_+10dB'], zs_best_10)} & {b(row['mix_+5dB'], zs_best_5)} & {b(row['mix_0dB'], zs_best_0)} & {b(row['macro'], zs_best_macro)} {ci_s} & {voic_s} & {rpa10_s} & {oct_s} \\\\"

    t_mir = [
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        "Tracker & Training exposure & Clean\\,$\\uparrow$ & +10\\,dB\\,$\\uparrow$ & +5\\,dB\\,$\\uparrow$ & 0\\,dB\\,$\\uparrow$ & Macro F1\\,$\\uparrow$ [95\\% CI] & Voic.\\,$\\uparrow$ & RPA@10c\\,$\\uparrow$ & Oct.\\,$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for i, k in enumerate(zs_order):
        if i > 0:
            t_mir.append("\\rowdiv")
        if k in ("HSPE v2", "HSPE-Fast v2"):
            t_mir.append("\\rowcolor{hspeblue!6}")
        t_mir.append(fmt_mir_row(k, is_zs=True))
    t_mir.append("\\midrule")
    t_mir.append("\\multicolumn{10}{@{}l}{\\textit{In-domain MIR-1K or large-scale singing-ensemble references}} \\\\")
    for i, k in enumerate(indom_order):
        if i > 0:
            t_mir.append("\\rowdiv")
        t_mir.append(fmt_mir_row(k, is_zs=False))
    t_mir.append("\\bottomrule")
    t_mir.append("\\end{tabular}")
    (gen_dir / "table_mir1k.tex").write_text("\n".join(t_mir) + "\n")

    # 5. table_roughness.tex
    t_rgh = [
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Simulated roughness (50 MIR-1K vocals)} & \\multicolumn{3}{c}{Held-out natural singing F1} & \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Model & Clean RPA & $p_2$ ($-18$\\,dB) $f_0/2$\\,$\\downarrow$ & $p_3$ hi-$F_0$ $f_0/3$\\,$\\downarrow$ & Vocal fry (21) & Lip trill (21) & Pharyngeal (33) & Notes \\\\",
        "\\midrule",
    ]
    rgh_rows = [
        ("HSPE V1.0", rgh["v10_off"], "No roughness aug."),
        ("HSPE V1.1", rgh["v11_off"], "Ungated $p_2/p_3$ fine-tune"),
        ("\\textbf{HSPE (V2)}", rgh["v2_off"], "High-$F_0$-gated ($\\ge 270$\\,Hz)"),
        ("HSPE-Fast V1.0", rgh["v10_fast"], "No roughness aug."),
        ("HSPE-Fast V1.1", rgh["v11_fast"], "Ungated $p_2/p_3$ fine-tune"),
        ("\\textbf{HSPE-Fast (V2)}", rgh["v2_fast"], "High-$F_0$-gated ($\\ge 275$\\,Hz)"),
    ]
    for i, (nm, row, note) in enumerate(rgh_rows):
        if i == 3:
            t_rgh.append("\\midrule")
        elif i > 0:
            t_rgh.append("\\rowdiv")
        if "V2" in nm:
            t_rgh.append("\\rowcolor{hspeblue!6}")
        t_rgh.append(
            f"{nm} & {row['clean_rpa']:.2f}\\% & {row['p2_m025_s2']:.2f}\\% & {row['p3_hiF0_s3']:.2f}\\% & "
            f"{row['vocal_fry']:.4f} & {row['lip_trill']:.4f} & {row['Pharyngeal']:.4f} & {note} \\\\"
        )
    t_rgh.append("\\bottomrule")
    t_rgh.append("\\end{tabular}")
    (gen_dir / "table_roughness.tex").write_text("\n".join(t_rgh) + "\n")

    # 6. table_corpora.tex (Appendix: 10 corpora x 12 trackers + v1.1)
    corpora = sorted(m12["HSPE v2"]["corpora"].keys())
    short_c = {
        "APLAWD": "APLAWD", "AVID": "AVID", "Bach10Synth": "Bach10", "FDA": "FDA", "KEELE": "KEELE",
        "OSFGlottis": "OSFGl.", "SVD": "SVD", "SpeechSynth": "SpSynth", "URMP": "URMP", "Vocadito": "Vocad.",
    }
    best_by_c = {c: max(m12[k]["corpora"][c] for k in order_12) for c in corpora}
    t_corp = [
        "\\begin{tabular}{@{}l" + "r" * len(corpora) + "r@{}}",
        "\\toprule",
        "Tracker & " + " & ".join(short_c[c] for c in corpora) + " & Mean \\\\",
        "\\midrule",
    ]
    for i, k in enumerate(order_12):
        if i > 0:
            t_corp.append("\\rowdiv")
        row = m12[k]
        if k in ("HSPE v2", "HSPE-Fast v2"):
            t_corp.append("\\rowcolor{hspeblue!6}")
        vals = []
        for c in corpora:
            v = row["corpora"][c]
            vals.append(f"\\textbf{{{v:.3f}}}" if abs(v - best_by_c[c]) < 1e-6 else f"{v:.3f}")
        disp = f"\\textbf{{{display_names.get(k, k)}}}" if k in ("HSPE v2", "HSPE-Fast v2") else display_names.get(k, k)
        t_corp.append(f"{disp} & " + " & ".join(vals) + f" & {row['score']:.4f} \\\\")
    t_corp.append("\\midrule")
    for i, k in enumerate(("HSPE v1.1", "HSPE-Fast v1.1")):
        if i > 0:
            t_corp.append("\\rowdiv")
        row = v11[k]
        vals = [f"{row['corpora'][c]:.3f}" for c in corpora]
        t_corp.append(f"{display_names.get(k, k)} & " + " & ".join(vals) + f" & {row['score']:.4f} \\\\")
    t_corp.append("\\bottomrule")
    t_corp.append("\\end{tabular}")
    (gen_dir / "table_corpora.tex").write_text("\n".join(t_corp) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="Fallback to completed v2_clean_flagship/fast_v2_105ep if definitive runs are still training")
    ap.add_argument("--redraw-only", action="store_true", help="Redraw tables & figures from cached generated/paper_data.json without re-running bootstrap")
    ap.add_argument("--out-dir", type=Path, default=REPO / "paper/manuscript_v2")
    args = ap.parse_args()

    setup_mpl()

    if args.redraw_only:
        gen_dir = args.out_dir / "generated"
        fig_dir = args.out_dir / "figures"
        data = json.loads((gen_dir / "paper_data.json").read_text())
        ship_mir_p = REPO / "runs/ship/mir/mir1k_results.json"
        if ship_mir_p.is_file():
            sm = json.loads(ship_mir_p.read_text())
            sm_map = {row["model"]: row for row in sm["macro"]}
            for alias, mk in [("HSPE v1.1", "HSPE"), ("HSPE-Fast v1.1", "HSPE-Fast")]:
                if mk in sm_map:
                    row = sm_map[mk]
                    data["mir1k"][alias].update({
                        "ci": [float(row["ci_low"]), float(row["ci_high"])],
                        "voicing_f1": float(row["mean_voicing_f1"]),
                        "rpa_50c": float(row["mean_rpa_50c"]),
                        "rpa_10c": float(row["mean_rpa_10c"]),
                        "octave_err_pct": float(row["mean_octave_err_pct"]),
                    })
            (gen_dir / "paper_data.json").write_text(json.dumps(data, indent=2) + "\n")
        write_tables_and_macros(data, gen_dir, is_draft=bool(data.get("is_draft", False)))
        make_fig1_architecture(data, fig_dir / "fig1_architecture.pdf")
        make_fig2_ablation_and_lag(data, fig_dir / "fig2_ablation_and_lag.pdf")
        make_fig3_pareto_and_conditions(data, fig_dir / "fig3_pareto_and_conditions.pdf")
        make_fig4_mir1k_and_roughness(data, fig_dir / "fig4_mir1k_and_roughness.pdf")
        print(f"Redrew all tables & figures from cached {gen_dir / 'paper_data.json'}")
        return

    v2_off_dir = REPO / "runs/v2_research/v2_clean_flagship_65ep"
    v2_dual_dir = REPO / "runs/v2_research/hspe_v2_offline_75ep"
    v2_fast_dir = REPO / "runs/v2_research/hspe_v2_fast_100ep"
    is_draft = False

    if not (v2_off_dir / "v2_summary.json").is_file():
        raise FileNotFoundError(f"Missing {v2_off_dir / 'v2_summary.json'}")
    if not (v2_fast_dir / "v2_summary.json").is_file():
        raise FileNotFoundError(f"Missing {v2_fast_dir / 'v2_summary.json'}")

    full_cells = REPO / "runs/full_benchmark/cells"
    run_meta = pb_score.load_run(str(full_cells))
    design = pb_score.Design(**run_meta["design"])

    # --- 1. Main 12-tracker pool ---
    print("[1/4] Scoring 12-tracker pitch-benchmark pool (20,000 bootstrap draws)...")
    ext_rows = load_external_cells(full_cells, EXTERNAL_TRACKERS)
    v2_off_rows = load_hspe_cells(v2_off_dir / "bench_cells", "HSPE v2")
    v2_fast_rows = load_hspe_cells(v2_fast_dir / "bench_cells", "HSPE-Fast v2")
    res_12 = score_pool(ext_rows + v2_off_rows + v2_fast_rows, design)

    # Attach probes and CPU speeds to main_12
    full_sum = json.loads((REPO / "paper/release/full_summary.json").read_text())
    fs_map = {row["tracker"]: row for row in full_sum["overview"]}
    for name in EXTERNAL_TRACKERS:
        res_12["algos"][name]["cpu_xrt"] = float(fs_map[name]["cpu_xrt"]) if fs_map[name]["cpu_xrt"] is not None else None
        res_12["algos"][name]["cpu_sd"] = float(fs_map[name]["cpu_sd"]) if fs_map[name]["cpu_sd"] is not None else None
        p_info = read_probe_info(full_cells, name)
        res_12["algos"][name]["lag"] = p_info["max_abs_ms"]
        res_12["algos"][name]["n_bands"] = p_info["n_bands"]
        res_12["algos"][name]["bands"] = p_info["bands"]

    for alias, rdir in [("HSPE v2", v2_off_dir), ("HSPE-Fast v2", v2_fast_dir)]:
        sp = read_speed_info(rdir / "bench_cells", "HSPE")
        pr = read_probe_info(rdir / "bench_cells", "HSPE")
        res_12["algos"][alias]["cpu_xrt"] = sp["median"]
        res_12["algos"][alias]["cpu_sd"] = sp["sd"]
        res_12["algos"][alias]["lag"] = pr["max_abs_ms"]
        res_12["algos"][alias]["n_bands"] = pr["n_bands"]
        res_12["algos"][alias]["bands"] = pr["bands"]

    # --- 2. 14-tracker pool (adds v1.1 Offline & Fast for exact paired contrasts) ---
    print("[2/4] Scoring 14-tracker pool (with HSPE v1.1 & HSPE-Fast v1.1)...")
    v11_off_dir = REPO / "runs/v1_1_offline"
    v11_fast_dir = REPO / "runs/v1_1_fast"
    v11_off_rows = load_hspe_cells(v11_off_dir / "bench_cells", "HSPE v1.1")
    v11_fast_rows = load_hspe_cells(v11_fast_dir / "bench_cells", "HSPE-Fast v1.1")
    res_14 = score_pool(ext_rows + v2_off_rows + v2_fast_rows + v11_off_rows + v11_fast_rows, design)

    v11_speed = json.loads((REPO / "paper/v1.1.0/speed.json").read_text())
    v11_refs = {}
    for alias, rdir, sp_key in [
        ("HSPE v1.1", v11_off_dir, "new_offline"),
        ("HSPE-Fast v1.1", v11_fast_dir, "new_fast"),
    ]:
        row = dict(res_14["algos"][alias])
        pr = read_probe_info(rdir / "bench_cells", "HSPE")
        row["lag"] = pr["max_abs_ms"]
        row["n_bands"] = pr["n_bands"]
        row["bands"] = pr["bands"]
        row["cpu_xrt"] = float(v11_speed[sp_key]["median"])
        row["cpu_sd"] = float(v11_speed[sp_key]["sd"])
        v11_refs[alias] = row

    def make_contrast(a: str, b: str, res_obj: dict) -> dict:
        p = paired_delta(res_obj["reps"], a, b)
        p["delta_pp"] = float((res_obj["algos"][a]["score"] - res_obj["algos"][b]["score"]) * 100.0)
        return p

    paired_14 = {
        "v2off_vs_v11off": make_contrast("HSPE v2", "HSPE v1.1", res_14),
        "v2off_vs_astra": make_contrast("HSPE v2", "AstraF0", res_14),
        "v2off_vs_swift": make_contrast("HSPE v2", "SwiftF0", res_14),
        "v2off_vs_rmvpe": make_contrast("HSPE v2", "RMVPE", res_14),
        "v2fast_vs_v11fast": make_contrast("HSPE-Fast v2", "HSPE-Fast v1.1", res_14),
        "v2fast_vs_astra": make_contrast("HSPE-Fast v2", "AstraF0", res_14),
        "v2fast_vs_swift": make_contrast("HSPE-Fast v2", "SwiftF0", res_14),
        "v2fast_vs_rmvpe": make_contrast("HSPE-Fast v2", "RMVPE", res_14),
    }

    # --- 3. Ablation pool ---
    print("[3/4] Scoring controlled ablation pool...")
    ab_dirs = {
        "A0": REPO / "runs/v2_research/ablation_a0_minimal",
        "A1": REPO / "runs/v2_research/ablation_a1_harm",
        "A2": REPO / "runs/v2_research/ablation_a2_phase",
        "C1": REPO / "runs/v2_research/clean_v2_1stft_55ep",
        "pyramid_v2": REPO / "runs/v2_research/pyramid_v2_55ep",
        "v2_off": v2_off_dir,
        "dual_160": v2_dual_dir,
        "v2_pro_soup": REPO / "runs/v2_research/v2_pro_soup",
        "v2_pro_sym15": REPO / "runs/v2_research/v2_pro_sym15",
        "v11_off": v11_off_dir,
    }
    ab_rows = []
    for k, d in ab_dirs.items():
        ab_rows.extend(load_hspe_cells(d / "bench_cells", k))
    res_ab = score_pool(ab_rows, design)

    ablations = {}
    for k, d in ab_dirs.items():
        row = dict(res_ab["algos"][k])
        pr = read_probe_info(d / "bench_cells", "HSPE")
        sp = read_speed_info(d / "bench_cells", "HSPE")
        exp = read_export_info(d)
        mir_r = read_mir1k_from_run(d)
        row["lag"] = pr["max_abs_ms"]
        row["bands"] = pr["bands"]
        row["n_bands"] = pr["n_bands"]
        row["cpu_xrt"] = float(v11_speed["new_offline"]["median"]) if k == "v11_off" else sp["median"]
        row["params"] = exp["params"]
        row["onnx_mb"] = (exp["onnx_bytes"] / 1e6) if exp["onnx_bytes"] else None
        if k == "v11_off":
            mp = json.loads((REPO / "paper/v1.1.0/mir-paired.json").read_text())
            row["mir1k"] = float(mp["HSPE"]["new"])
        else:
            row["mir1k"] = mir_r["macro"] if mir_r else None
        ablations[k] = row

    ablation_deltas = {
        "A0_to_A1": make_contrast("A1", "A0", res_ab),
        "A1_to_A2": make_contrast("A2", "A1", res_ab),
        "A2_to_C1": make_contrast("C1", "A2", res_ab),
        "C1_to_v2off": make_contrast("v2_off", "C1", res_ab),
        "v2off_to_dual160": make_contrast("dual_160", "v2_off", res_ab),
        "C1_to_pyramid": make_contrast("pyramid_v2", "C1", res_ab),
        "v2off_to_v2pro": make_contrast("v2_pro_soup", "v2_off", res_ab),
    }

    # --- 4. MIR-1K, Subharmonic Roughness, Natural Singing, Streaming ---
    print("[4/4] Assembling MIR-1K, roughness/natural, and streaming parity tables...")
    mr_raw = json.loads((REPO / "paper/release/mir1k_results.json").read_text())
    mp_v11 = json.loads((REPO / "paper/v1.1.0/mir-paired.json").read_text())
    mir1k = {}
    mr_macro_map = {row["model"]: row for row in mr_raw["macro"]}
    mr_cond_map: Dict[str, Dict[str, dict]] = {}
    for row in mr_raw["by_condition"]:
        mr_cond_map.setdefault(row["model"], {})[row["condition"]] = row

    for name in ["SwiftF0", "FCPE", "Harvest", "Praat", "RMVPE", "AstraF0", "PESTO"]:
        m = mr_macro_map[name]
        c = mr_cond_map[name]
        mir1k[name] = {
            "macro": float(m["mean_pitch_f1_50c"]),
            "ci": [float(m["ci_low"]), float(m["ci_high"])],
            "voicing_f1": float(m["mean_voicing_f1"]),
            "rpa_50c": float(m["mean_rpa_50c"]),
            "rpa_10c": float(m["mean_rpa_10c"]),
            "octave_err_pct": float(m["mean_octave_err_pct"]),
            "clean": float(c["clean"]["pitch_f1_50c"]),
            "mix_+10dB": float(c["mix_+10dB"]["pitch_f1_50c"]),
            "mix_+5dB": float(c["mix_+5dB"]["pitch_f1_50c"]),
            "mix_0dB": float(c["mix_0dB"]["pitch_f1_50c"]),
        }

    # v1.1 MIR-1K (default 0.5, enriched with full ship run columns when present)
    ship_mir_p = REPO / "runs/ship/mir/mir1k_results.json"
    sm_map = {row["model"]: row for row in json.loads(ship_mir_p.read_text())["macro"]} if ship_mir_p.is_file() else {}
    for alias, mp_key in [("HSPE v1.1", "HSPE"), ("HSPE-Fast v1.1", "HSPE-Fast")]:
        bc = mp_v11[mp_key]["by_condition"]
        extra = sm_map.get(mp_key, {})
        mir1k[alias] = {
            "macro": float(mp_v11[mp_key]["new"]),
            "ci": [float(extra["ci_low"]), float(extra["ci_high"])] if "ci_low" in extra else None,
            "voicing_f1": float(extra["mean_voicing_f1"]) if "mean_voicing_f1" in extra else None,
            "rpa_50c": float(extra["mean_rpa_50c"]) if "mean_rpa_50c" in extra else None,
            "rpa_10c": float(extra["mean_rpa_10c"]) if "mean_rpa_10c" in extra else None,
            "octave_err_pct": float(extra["mean_octave_err_pct"]) if "mean_octave_err_pct" in extra else None,
            "clean": float(bc["clean"][1]),
            "mix_+10dB": float(bc["mix_+10dB"][1]),
            "mix_+5dB": float(bc["mix_+5dB"][1]),
            "mix_0dB": float(bc["mix_0dB"][1]),
        }

    mir1k["HSPE v2"] = read_mir1k_from_run(v2_off_dir)
    mir1k["HSPE-Fast v2"] = read_mir1k_from_run(v2_fast_dir)

    # Roughness + Natural singing
    st_v10 = json.loads((REPO / "paper/v1.1.0/stress-release.json").read_text())
    st_v11 = json.loads((REPO / "paper/v1.1.0/stress-v1.1.0.json").read_text())
    nat_v11 = json.loads((REPO / "paper/v1.1.0/natural.json").read_text())
    st_v2off, nat_v2off = read_stress_and_natural(v2_off_dir)
    st_v2fst, nat_v2fst = read_stress_and_natural(v2_fast_dir)

    def pack_rgh(st_d: dict, fry: float, trill: float, phar: float) -> dict:
        return {
            "clean_rpa": float(st_d["clean"]["rpa"]),
            "p2_m025_rpa": float(st_d["p2_m0.25 (-18dB)"]["rpa"]),
            "p2_m025_s2": float(st_d["p2_m0.25 (-18dB)"]["s2"]),
            "p3_m030_s3": float(st_d["p3_m0.30 (-16dB)"]["s3"]),
            "p3_hiF0_rpa": float(st_d["p3_hiF0 (f0>=320)"]["rpa"]),
            "p3_hiF0_s3": float(st_d["p3_hiF0 (f0>=320)"]["s3"]),
            "vocal_fry": float(fry),
            "lip_trill": float(trill),
            "Pharyngeal": float(phar),
        }

    roughness = {
        "v10_off": pack_rgh(st_v10["HSPE"], nat_v11["vocal_fry"]["f1"]["v10offline"], nat_v11["lip_trill"]["f1"]["v10offline"], nat_v11["Pharyngeal"]["f1"]["v10offline"]),
        "v11_off": pack_rgh(st_v11["HSPE"], nat_v11["vocal_fry"]["f1"]["offline"], nat_v11["lip_trill"]["f1"]["offline"], nat_v11["Pharyngeal"]["f1"]["offline"]),
        "v2_off": pack_rgh(st_v2off, nat_v2off["vocal_fry"]["f1"], nat_v2off["lip_trill"]["f1"], nat_v2off["Pharyngeal"]["f1"]),
        "v10_fast": pack_rgh(st_v10["HSPE-Fast"], nat_v11["vocal_fry"]["f1"]["v10fast"], nat_v11["lip_trill"]["f1"]["v10fast"], nat_v11["Pharyngeal"]["f1"]["v10fast"]),
        "v11_fast": pack_rgh(st_v11["HSPE-Fast"], nat_v11["vocal_fry"]["f1"]["state"], nat_v11["lip_trill"]["f1"]["state"], nat_v11["Pharyngeal"]["f1"]["state"]),
        "v2_fast": pack_rgh(st_v2fst, nat_v2fst["vocal_fry"]["f1"], nat_v2fst["lip_trill"]["f1"], nat_v2fst["Pharyngeal"]["f1"]),
    }

    # Streaming parity check for Fast v2
    stream_json = v2_fast_dir / "stream_check.json"
    if not stream_json.is_file():
        stream_json = REPO / "runs/v2_research/fast_v2_105ep/stream_check.json"
    if not stream_json.is_file():
        stream_json = REPO / "paper/v1.1.0/parity.json"
    stream_v2 = json.loads(stream_json.read_text())

    v2_off_meta = read_export_info(v2_off_dir)
    v2_off_meta["speed_median"] = res_12["algos"]["HSPE v2"]["cpu_xrt"]
    v2_fast_meta = read_export_info(v2_fast_dir)
    v2_fast_meta["speed_median"] = res_12["algos"]["HSPE-Fast v2"]["cpu_xrt"]

    data = {
        "is_draft": is_draft,
        "v2_off_dir": str(v2_off_dir),
        "v2_fast_dir": str(v2_fast_dir),
        "v2_off_meta": v2_off_meta,
        "v2_fast_meta": v2_fast_meta,
        "main_12": res_12["algos"],
        "v11_refs": v11_refs,
        "paired_14": paired_14,
        "ablations": ablations,
        "ablation_deltas": ablation_deltas,
        "mir1k": mir1k,
        "roughness": roughness,
        "stream_v2": stream_v2,
    }

    gen_dir = args.out_dir / "generated"
    fig_dir = args.out_dir / "figures"
    gen_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (gen_dir / "paper_data.json").write_text(json.dumps(data, indent=2) + "\n")

    write_tables_and_macros(data, gen_dir, is_draft=is_draft)

    print("Generating vector PDF figures...")
    make_fig1_architecture(data, fig_dir / "fig1_architecture.pdf")
    make_fig2_ablation_and_lag(data, fig_dir / "fig2_ablation_and_lag.pdf")
    make_fig3_pareto_and_conditions(data, fig_dir / "fig3_pareto_and_conditions.pdf")
    make_fig4_mir1k_and_roughness(data, fig_dir / "fig4_mir1k_and_roughness.pdf")

    print(f"Done! Assets written to {args.out_dir} (draft={is_draft})")
    print(f"  HSPE v2:      PB={data['main_12']['HSPE v2']['score']:.5f} (W-L-U {data['main_12']['HSPE v2']['beats']}-{data['main_12']['HSPE v2']['loses_to']}-{data['main_12']['HSPE v2']['undetermined']}), Clean={data['main_12']['HSPE v2']['clean']:.4f}, Lag={data['main_12']['HSPE v2']['lag']:.2f}ms, MIR-1K={mir1k['HSPE v2']['macro']:.4f}")
    print(f"  HSPE-Fast v2: PB={data['main_12']['HSPE-Fast v2']['score']:.5f} (W-L-U {data['main_12']['HSPE-Fast v2']['beats']}-{data['main_12']['HSPE-Fast v2']['loses_to']}-{data['main_12']['HSPE-Fast v2']['undetermined']}), Clean={data['main_12']['HSPE-Fast v2']['clean']:.4f}, Lag={data['main_12']['HSPE-Fast v2']['lag']:.2f}ms, MIR-1K={mir1k['HSPE-Fast v2']['macro']:.4f}")


if __name__ == "__main__":
    main()
