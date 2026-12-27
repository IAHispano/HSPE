"""Generate publication-grade SVG and PNG figures for HSPE documentation and paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Published pitch-benchmark v2.1 reference numbers (Ryzen 9 8945HS speed, identical eval corpora)
# Used ONLY for background reference markers not run locally, clearly distinguished in legend.
PUBLISHED_V21_REF = {
    "FCPE": (0.728, 27.8),
    "TorchCREPE": (0.691, 0.4),
    "CREPE": (0.689, 0.4),
    "PESTO": (0.680, 20.0),
    "RAPT": (0.640, 1276.6),
    "HarmoF0": (0.639, 4.1),
    "SWIPE": (0.610, 50.3),
    "SPICE": (0.602, 86.2),
    "YAAPT": (0.560, 50.5),
    "PENN": (0.560, 4.7),
    "BasicPitch": (0.557, 59.7),
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_fig(fig: plt.Figure, out_dirs: list[Path], stem: str) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=300)
        fig.savefig(d / f"{stem}.svg")
        fig.savefig(d / f"{stem}.pdf")
    plt.close(fig)


def plot_pareto(full_summary: dict, out_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    local_names = {row["tracker"] for row in full_summary["overview"]}

    # Background published references not run locally
    ref_x, ref_y, ref_labels = [], [], []
    for name, (f1, spd) in PUBLISHED_V21_REF.items():
        if name not in local_names:
            ref_x.append(spd)
            ref_y.append(f1)
            ref_labels.append(name)
    if ref_x:
        ax.scatter(
            ref_x,
            ref_y,
            s=42,
            facecolors="none",
            edgecolors="#8a94a6",
            linewidths=1.2,
            label="Published v2.1 ref (Ryzen 9)",
            zorder=2,
        )
        for x, y, lbl in zip(ref_x, ref_y, ref_labels):
            dx, dy = 5, 2
            if lbl == "CREPE":
                dx, dy = 5, -9
            elif lbl == "TorchCREPE":
                dx, dy = 5, 4
            elif lbl == "YAAPT":
                dx, dy = -38, 4
            elif lbl == "BasicPitch":
                dx, dy = -56, -11
            ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color="#6b7280")

    # Locally measured trackers on the exact same CPU core
    pareto_pts = []
    for row in full_summary["overview"]:
        name = row["tracker"]
        x = row["cpu_xrt"]
        y = row["pitch_f1"]
        if x is None or y is None:
            continue
        pareto_pts.append((x, y, name))
        if name == "HSPE":
            ax.scatter([x], [y], s=140, color="#2563eb", marker="*", zorder=6, label="HSPE (Offline, local 1-core)")
            ax.annotate(
                f"HSPE ({y:.3f}, {x:.0f}×)",
                (x, y),
                xytext=(-10, 9),
                textcoords="offset points",
                fontsize=9.2,
                fontweight="bold",
                color="#1d4ed8",
            )
        elif name in ("HSPE-Fast", "HSPE-Realtime"):
            ax.scatter([x], [y], s=115, color="#059669", marker="D", zorder=6, label="HSPE-Fast (Causal, local 1-core)")
            ax.annotate(
                f"HSPE-Fast ({y:.3f}, {x:.0f}×)",
                (x, y),
                xytext=(8, 8),
                ha="left",
                textcoords="offset points",
                fontsize=8.6,
                fontweight="bold",
                color="#047857",
            )
        else:
            ax.scatter([x], [y], s=58, color="#374151", zorder=4)
            dx, dy = 6, 3
            if name == "SwiftF0":
                dx, dy = -62, -16
            elif name == "AstraF0":
                dx, dy = 8, -4
            elif name == "RMVPE":
                dx, dy = 7, 3
            elif name == "SHS":
                dx, dy = -34, 6
            elif name == "Praat":
                dx, dy = -40, -12
            elif name == "DIO":
                dx, dy = 6, -4
            elif name == "pYIN":
                dx, dy = 6, -3
            ax.annotate(f"{name} ({y:.3f})", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.3, color="#1f2937")

    # Local Pareto frontier (maximize both x and y)
    pts_sorted = sorted(pareto_pts, key=lambda t: t[0], reverse=True)
    frontier = []
    best_y = -1.0
    for x, y, _n in pts_sorted:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    frontier.sort(key=lambda t: t[0])
    if len(frontier) >= 2:
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#2563eb", linestyle="--", linewidth=1.3, alpha=0.65, label="Local Pareto frontier", zorder=3)

    ax.scatter([], [], s=58, color="#374151", label="Local baselines (same 1-core CPU)")
    ax.set_xscale("log")
    ax.set_xlim(0.25, 10000)
    ax.set_xlabel("Single-Core CPU Speed (× Real Time, log scale) → faster")
    ax.set_ylabel("Pitch F1 @ 50 cents (10 corpora × 8 degraded conditions) ↑")
    ax.set_title("Speed–Accuracy Pareto Frontier on pitch-benchmark v2.1")
    ax.set_ylim(0.48, 0.87)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.1)
    save_fig(fig, out_dirs, "pareto_speed_accuracy")


def plot_paired_study(decision: dict, out_dirs: list[Path]) -> None:
    seeds = [42, 137, 2026]
    models = decision["models"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # Panel A: Pitch F1 across seeds
    ax = axes[0]
    x = np.arange(len(seeds))
    w = 0.34
    d_f1 = [models[f"D{s}"]["pitch_f1"] for s in seeds]
    s_f1 = [models[f"S{s}"]["pitch_f1"] for s in seeds]
    d_err = [[models[f"D{s}"]["pitch_f1"] - models[f"D{s}"]["ci_low"] for s in seeds], [models[f"D{s}"]["ci_high"] - models[f"D{s}"]["pitch_f1"] for s in seeds]]
    s_err = [[models[f"S{s}"]["pitch_f1"] - models[f"S{s}"]["ci_low"] for s in seeds], [models[f"S{s}"]["ci_high"] - models[f"S{s}"]["pitch_f1"] for s in seeds]]
    ax.bar(x - w / 2, d_f1, width=w, yerr=d_err, capsize=3, color="#64748b", label="D: BiGRU")
    ax.bar(x + w / 2, s_f1, width=w, yerr=s_err, capsize=3, color="#2563eb", label="S: Sym-BiGRU")
    ax.axhline(decision["architectures"]["D"]["mean_pitch_f1"], color="#475569", linestyle=":", linewidth=1.2)
    ax.axhline(decision["architectures"]["S"]["mean_pitch_f1"], color="#1d4ed8", linestyle="--", linewidth=1.2)
    ax.set_xticks(x, [f"Seed {s}" for s in seeds])
    ax.set_ylabel("Macro Pitch F1@50c ↑")
    ax.set_title("A. Paired Benchmark Pitch F1")
    lo_y = min(min(d_f1), min(s_f1)) - 0.025
    hi_y = max(max(d_f1), max(s_f1)) + 0.025
    ax.set_ylim(lo_y, hi_y)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel B: Chirp timing alignment error
    ax = axes[1]
    d_lag = [models[f"D{s}"]["worst_abs_offset_ms"] or 0.0 for s in seeds]
    s_lag = [models[f"S{s}"]["worst_abs_offset_ms"] or 0.0 for s in seeds]
    ax.bar(x - w / 2, d_lag, width=w, color="#64748b", label="D: BiGRU")
    ax.bar(x + w / 2, s_lag, width=w, color="#2563eb", label="S: Sym-BiGRU")
    ax.axhline(2.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="2 ms warning line")
    ax.set_xticks(x, [f"Seed {s}" for s in seeds])
    ax.set_ylabel("Worst Abs Chirp Offset (ms) ↓")
    ax.set_title("B. Chirp Timing Alignment")
    ax.legend(fontsize=8.2)

    # Panel C: Interleaved 1-core CPU speed
    ax = axes[2]
    d_spd = [models[f"D{s}"]["one_core_xrt"] for s in seeds]
    s_spd = [models[f"S{s}"]["one_core_xrt"] for s in seeds]
    ax.bar(x - w / 2, d_spd, width=w, color="#64748b", label="D: BiGRU")
    ax.bar(x + w / 2, s_spd, width=w, color="#2563eb", label="S: Sym-BiGRU")
    ax.set_xticks(x, [f"Seed {s}" for s in seeds])
    ax.set_ylabel("1-Core CPU Speed (×RT) ↑")
    ax.set_title("C. Interleaved Single-Core Speed")
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(
        f"Controlled 6-Run Singer-Disjoint Architecture Selection · Winner: {decision['winner_preset']} ({decision['selected_checkpoint']})",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_fig(fig, out_dirs, "paired_architecture_study")


def plot_conditions(full_summary: dict, out_dirs: list[Path]) -> None:
    conds = ["clean", "level", "mic", "room", "room+mic", "scene", "scene+mic", "scene+room", "scene+room+mic"]
    preferred = ["HSPE", "HSPE-Fast", "AstraF0", "SwiftF0", "RMVPE", "FCPE", "PESTO", "Praat", "Harvest"]
    trackers = [t for t in preferred if t in full_summary["by_condition"]]
    colors = {
        "HSPE": "#2563eb",
        "HSPE-Fast": "#059669",
        "AstraF0": "#0284c7",
        "SwiftF0": "#f59e0b",
        "RMVPE": "#dc2626",
        "FCPE": "#7c3aed",
        "PESTO": "#db2777",
        "Praat": "#64748b",
        "Harvest": "#94a3b8",
    }
    markers = {
        "HSPE": "o",
        "HSPE-Fast": "D",
        "AstraF0": "p",
        "SwiftF0": "s",
        "RMVPE": "^",
        "FCPE": "v",
        "PESTO": "P",
        "Praat": "x",
        "Harvest": "+",
    }

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    x = np.arange(len(conds))
    for t in trackers:
        vals = [full_summary["by_condition"][t].get(c, np.nan) for c in conds]
        lw = 2.5 if t.startswith("HSPE") else 1.7
        ax.plot(x, vals, marker=markers.get(t, "o"), linewidth=lw, markersize=6, color=colors.get(t, "#333333"), label=t)

    ax.set_xticks(x, conds, rotation=22, ha="right")
    ax.set_ylabel("Macro Pitch F1 @ 50 cents ↑")
    ax.set_title("Acoustic Degradation Robustness Across the 2³ Factorial Matrix (10 Corpora)")
    ax.set_ylim(0.35, 1.00)
    ax.legend(ncol=min(4, len(trackers)), loc="lower left", frameon=True, framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, out_dirs, "condition_robustness")


def plot_mir1k(mir1k: dict, out_dirs: list[Path]) -> None:
    conds = mir1k["conditions"]
    preferred = ["HSPE", "HSPE-Fast", "AstraF0", "SwiftF0", "FCPE", "RMVPE", "PESTO", "Harvest", "Praat"]
    avail = {r["model"]: r["mean_pitch_f1_50c"] for r in mir1k["macro"]}
    models = sorted([m for m in preferred if m in avail], key=lambda m: -avail[m])
    lookup = {(r["model"], r["condition"]): r for r in mir1k["by_condition"]}

    color_map = {
        "HSPE": "#1B4F72",
        "HSPE-Fast": "#0E8A7D",
        "AstraF0": "#0284C7",
        "SwiftF0": "#D95F02",
        "RMVPE": "#DC2626",
        "FCPE": "#7C3AED",
        "PESTO": "#C2185B",
        "Harvest": "#64748B",
        "Praat": "#94A3B8",
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    x = np.arange(len(conds))
    n = len(models)
    w = min(0.80 / max(1, n), 0.12)

    for i, m in enumerate(models):
        vals = [lookup[(m, c)]["pitch_f1_50c"] for c in conds]
        errs = [
            [lookup[(m, c)]["pitch_f1_50c"] - lookup[(m, c)]["ci_low"] for c in conds],
            [lookup[(m, c)]["ci_high"] - lookup[(m, c)]["pitch_f1_50c"] for c in conds],
        ]
        offset = (i - (n - 1) / 2.0) * w
        lbl = f"{m} (trained on MIR-1K)" if m in ("RMVPE", "PESTO") else (f"{m} (5kh+RMVPE ens.)" if m == "AstraF0" else m)
        ax.bar(x + offset, vals, width=w * 0.90, yerr=errs, capsize=2, color=color_map.get(m, "#334155"), label=lbl)

    ax.set_xticks(x, ["Clean Vocal", "+10 dB Accomp.", "+5 dB Accomp.", "0 dB Accomp."][: len(conds)])
    ax.set_ylabel("Pitch F1 @ 50 cents ↑")
    ax.set_title(f"Independent Singing Confirmation on MIR-1K ({mir1k['clips']} clips, {mir1k['singers']} singers)", pad=52)
    ax.set_ylim(0.0, 1.03)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=8.3)
    fig.tight_layout()
    save_fig(fig, out_dirs, "mir1k_confirmation")


def plot_paper_combined(full_summary: dict, out_dirs: list[Path]) -> None:
    """Two-panel compact conference figure styled with rounded panel cards and Inter typography."""
    import matplotlib.patches as mpatches

    C_NAVY = "#1B4F72"
    C_TEAL = "#0E8A7D"
    C_TEAL_DK = "#0B6E64"
    C_CORAL = "#D95F02"
    C_PURPLE = "#7C3AED"
    C_PINK = "#C2185B"
    C_SLATE = "#475569"
    C_SLATE_LT = "#94A3B8"
    C_INK = "#0F172A"
    C_GRID = "#E2E8F0"
    C_CARD_BG = "#FAFBFD"
    C_CARD_EDGE = "#D8E2EE"

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.facecolor": "none",
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.alpha": 0.85,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "pdf.fonttype": 42,
    }):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0]})
        plt.subplots_adjust(wspace=0.22, bottom=0.21, top=0.89)

        # --- Panel (a): Speed-Accuracy Pareto ---
        local_names = {row["tracker"] for row in full_summary["overview"]}
        ref_x, ref_y, ref_labels = [], [], []
        for name, (f1, spd) in PUBLISHED_V21_REF.items():
            if name not in local_names:
                ref_x.append(spd)
                ref_y.append(f1)
                ref_labels.append(name)
        if ref_x:
            ax1.scatter(ref_x, ref_y, s=30, facecolors="none", edgecolors=C_SLATE_LT, linewidths=1.0, label="Published v2.1 ref (Ryzen 9)", zorder=2)
            for x, y, lbl in zip(ref_x, ref_y, ref_labels):
                dx, dy = 4, 2
                if lbl == "CREPE":
                    dx, dy = 4, -8
                elif lbl == "TorchCREPE":
                    dx, dy = 4, 3
                elif lbl == "YAAPT":
                    dx, dy = -28, 4
                elif lbl == "BasicPitch":
                    dx, dy = -42, -9
                elif lbl == "RAPT":
                    dx, dy = -24, -10
                elif lbl == "SWIPE":
                    dx, dy = 4, 5
                ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color="#64748B")

        pareto_pts = []
        for row in full_summary["overview"]:
            name = row["tracker"]
            x, y = row["cpu_xrt"], row["pitch_f1"]
            if x is None or y is None:
                continue
            pareto_pts.append((x, y, name))
            if name == "HSPE":
                ax1.scatter([x], [y], s=185, color=C_NAVY, marker="*", edgecolors="white", linewidths=0.7, zorder=8, label="HSPE (Offline, 1-core)")
                ax1.annotate(f"HSPE ({y:.3f}, {x:.0f}×)", (x, y), xytext=(-22, 10), textcoords="offset points", fontsize=7.9, fontweight="bold", color=C_NAVY)
            elif name in ("HSPE-Fast", "HSPE-Realtime"):
                ax1.scatter([x], [y], s=78, color=C_TEAL, marker="D", edgecolors="white", linewidths=0.7, zorder=8, label="HSPE-Fast (Causal)")
                ax1.annotate(f"HSPE-Fast ({y:.3f}, {x:.0f}×)", (x, y), xytext=(6, 8), ha="left", textcoords="offset points", fontsize=7.5, fontweight="bold", color=C_TEAL_DK)
            else:
                ax1.scatter([x], [y], s=44, color=C_SLATE, edgecolors="white", linewidths=0.5, zorder=5)
                dx, dy, ha = 5, 2, "left"
                if name == "SwiftF0":
                    dx, dy = -44, -12
                elif name == "AstraF0":
                    dx, dy = 6, -4
                elif name == "SHS":
                    dx, dy = 6, 4
                elif name == "Praat":
                    dx, dy, ha = -6, 1, "right"
                elif name == "DIO":
                    dx, dy = 5, -3
                ax1.annotate(name, (x, y), xytext=(dx, dy), ha=ha, textcoords="offset points", fontsize=7.2, color=C_INK)

        pts_sorted = sorted(pareto_pts, key=lambda t: t[0], reverse=True)
        frontier, best_y = [], -1.0
        for x, y, _n in pts_sorted:
            if y > best_y:
                frontier.append((x, y))
                best_y = y
        frontier.sort(key=lambda t: t[0])
        if len(frontier) >= 2:
            ax1.plot([p[0] for p in frontier], [p[1] for p in frontier], color=C_NAVY, linestyle="--", linewidth=1.2, alpha=0.65, label="Local Pareto frontier", zorder=3)
        ax1.scatter([], [], s=44, color=C_SLATE, edgecolors="white", linewidths=0.5, label="Local baselines (1-core)")
        ax1.set_xscale("log")
        ax1.set_xlim(0.25, 13000)
        ax1.set_ylim(0.48, 0.885)
        ax1.set_xlabel("Single-Core CPU Speed (× Real Time, log scale)", fontsize=8.1, color=C_INK)
        ax1.set_ylabel("Macro Pitch F1 @ 50 cents", fontsize=8.1, color=C_INK)
        t1 = ax1.text(0.5, 1.035, "Speed vs. Pitch Accuracy Pareto Frontier", transform=ax1.transAxes, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_INK)
        ax1.legend(loc="upper left", frameon=False, fontsize=6.9, handlelength=1.4)

        # --- Panel (b): 2^3 Acoustic Degradation Matrix ---
        conds = ["clean", "level", "mic", "room", "room+mic", "scene", "scene+mic", "scene+room", "scene+room+mic"]
        short_lbls = ["clean", "level", "mic", "room", "r+m", "scene", "s+m", "s+r", "s+r+m"]
        preferred = ["HSPE", "HSPE-Fast", "AstraF0", "SwiftF0", "RMVPE", "FCPE", "PESTO", "Praat", "Harvest"]
        trackers = [t for t in preferred if t in full_summary["by_condition"]]
        colors = {
            "HSPE": C_NAVY,
            "HSPE-Fast": C_TEAL,
            "AstraF0": "#0284C7",
            "SwiftF0": C_CORAL,
            "RMVPE": "#DC2626",
            "FCPE": C_PURPLE,
            "PESTO": C_PINK,
            "Praat": C_SLATE,
            "Harvest": C_SLATE_LT,
        }
        markers = {"HSPE": "o", "HSPE-Fast": "D", "AstraF0": "p", "SwiftF0": "s", "RMVPE": "^", "FCPE": "v", "PESTO": "P", "Praat": "x", "Harvest": "+"}
        x = np.arange(len(conds))
        for t in trackers:
            vals = [full_summary["by_condition"][t].get(c, np.nan) for c in conds]
            lw = 2.2 if t.startswith("HSPE") else 1.35
            ms = 5.0 if t.startswith("HSPE") else 4.2
            ax2.plot(x, vals, marker=markers.get(t, "o"), linewidth=lw, markersize=ms, color=colors.get(t, "#333"), label=t)
        ax2.set_xticks(x, short_lbls, rotation=22, ha="right", fontsize=7.9)
        ax2.set_ylabel("Macro Pitch F1 @ 50 cents", fontsize=8.1, color=C_INK)
        ax2.set_xlabel("Acoustic Degradation Panel (10-Corpus Macro Average)", fontsize=8.1, color=C_INK)
        t2 = ax2.text(0.5, 1.035, "Acoustic Robustness Across the 2³ Matrix", transform=ax2.transAxes, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_INK)
        ax2.set_ylim(0.36, 0.99)
        ax2.legend(ncol=2, loc="lower left", frameon=False, fontsize=7.0, handlelength=1.5)

        # Wrap both axes in aligned subtle rounded cards
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        boxes = []
        for ax in (ax1, ax2):
            bb = ax.get_tightbbox(renderer)
            p0 = inv.transform((bb.x0, bb.y0))
            p1 = inv.transform((bb.x1, bb.y1))
            boxes.append([p0[0] - 0.012, p0[1] - 0.022, p1[0] + 0.014, p1[1] + 0.024])
        gy0 = min(b[1] for b in boxes)
        gy1 = max(b[3] for b in boxes)
        for b in boxes:
            b[1], b[3] = gy0, gy1
        if boxes[1][0] - boxes[0][2] < 0.016:
            mid = 0.5 * (boxes[0][2] + boxes[1][0])
            boxes[0][2] = mid - 0.008
            boxes[1][0] = mid + 0.008
        for txt, (x0, y0, x1, y1) in zip((t1, t2), boxes):
            disp = txt.get_transform().transform(txt.get_position())
            fxy = inv.transform(disp)
            txt.set_transform(fig.transFigure)
            txt.set_position((0.5 * (x0 + x1), fxy[1]))
        for x0, y0, x1, y1 in boxes:
            w, h = x1 - x0, y1 - y0
            fig.patches.append(mpatches.FancyBboxPatch((x0 + 0.0018, y0 - 0.006), w, h, boxstyle="round,pad=0.0,rounding_size=0.016", transform=fig.transFigure, facecolor=C_INK, edgecolor="none", alpha=0.036, zorder=-20, clip_on=False))
            fig.patches.append(mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.016", transform=fig.transFigure, facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE, linewidth=0.95, zorder=-19, clip_on=False))

        save_fig(fig, out_dirs, "fig_pareto_and_robustness")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, default=Path("runs/finals/decision.json"))
    parser.add_argument("--full-bench", type=Path, default=Path("runs/full_benchmark/full_summary.json"))
    parser.add_argument("--mir1k", type=Path, default=Path("runs/independent_eval/mir1k/mir1k_results.json"))
    parser.add_argument("--out", nargs="+", type=Path, default=[Path("paper/figures"), Path("paper/manuscript/figures")])
    args = parser.parse_args()

    setup_style()
    if args.decision.is_file():
        plot_paired_study(json.loads(args.decision.read_text()), args.out)
        print("[figures] Generated paired_architecture_study")
    if args.full_bench.is_file():
        fb = json.loads(args.full_bench.read_text())
        plot_pareto(fb, args.out)
        plot_conditions(fb, args.out)
        plot_paper_combined(fb, args.out)
        print("[figures] Generated pareto_speed_accuracy, condition_robustness, and fig_pareto_and_robustness")
    if args.mir1k.is_file():
        plot_mir1k(json.loads(args.mir1k.read_text()), args.out)
        print("[figures] Generated mir1k_confirmation")


if __name__ == "__main__":
    main()
