"""Generate pure-vector SVG -> PDF/PNG architecture diagram for HSPE.

Uses Inter typography, pure-vector 2-layer soft card elevation, exact calibrated
pill badges, smooth cubic Bezier & rounded-corner orthogonal connectors with
white-halo crossing separation, crisp port sockets, and tapered arrowheads,
compiled to resolution-independent PDF and 300-DPI PNG via rsvg-convert.
"""

from __future__ import annotations

import html
import math
import re
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# Unified Publication Palette (synced with paper accent RGB 27, 79, 114)
# ---------------------------------------------------------------------------
INK = "#0F172A"
TEXT_MUTED = "#475569"
TEXT_SUB = "#64748B"

NAVY = "#1B4F72"
NAVY_SOFT = "#EFF6FF"
NAVY_TINT = "#F4F8FC"
NAVY_BORDER = "#8FB6D9"

TEAL = "#0E8A7D"
TEAL_DARK = "#0B6E64"
TEAL_SOFT = "#ECFDF5"
TEAL_TINT = "#F2FBF9"
TEAL_BORDER = "#7BD4C7"

CORAL = "#D95F02"
CORAL_DARK = "#B44B00"
CORAL_SOFT = "#FFF7ED"
CORAL_TINT = "#FFFBF5"
CORAL_BORDER = "#FDBA74"

SLATE = "#334155"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#CBD5E1"
SLATE_BG = "#F8FAFC"
WHITE = "#FFFFFF"

FONT_SANS = "Inter, DejaVu Sans, sans-serif"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def rich_svg_text(text: str) -> str:
    """Convert _{sub}, ^{sup}, and *italic* markup into crisp Pango/Cairo SVG tspans."""
    pattern = re.compile(r"([_^])\{([^}]+)\}|\*([^*]+)\*")
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            out.append(esc(text[pos : m.start()]))
        if m.group(1) == "_":
            inner = esc(m.group(2))
            out.append(
                f'<tspan dy="2.4" font-size="73%">{inner}</tspan>'
                f'<tspan dy="-2.4" font-size="100%">&#8203;</tspan>'
            )
        elif m.group(1) == "^":
            inner = esc(m.group(2))
            out.append(
                f'<tspan dy="-3.0" font-size="73%">{inner}</tspan>'
                f'<tspan dy="3.0" font-size="100%">&#8203;</tspan>'
            )
        else:
            inner = esc(m.group(3))
            out.append(f'<tspan font-style="italic">{inner}</tspan>')
        pos = m.end()
    if pos < len(text):
        out.append(esc(text[pos:]))
    return "".join(out)


def measure_text_px(text: str, font_size: float, bold: bool = False) -> float:
    """Calibrated visual width estimator for Inter at given font_size."""
    sub_scale = 0.72
    total = 0.0
    pattern = re.compile(r"([_^])\{([^}]+)\}|\*([^*]+)\*")
    pos = 0

    def _w(s: str, scale: float) -> float:
        acc = 0.0
        for ch in s:
            if ch in "ilI1.,|:;'!·[]()":
                acc += 0.29
            elif ch in "fjtfr ":
                acc += 0.36
            elif ch in "mwMW@":
                acc += 0.80
            elif ch.isupper():
                acc += 0.72
            else:
                acc += 0.56
        return acc * font_size * scale * (1.04 if bold else 1.00)

    for m in pattern.finditer(text):
        if m.start() > pos:
            total += _w(text[pos : m.start()], 1.0)
        if m.group(1):
            total += _w(m.group(2), sub_scale)
        else:
            total += _w(m.group(3), 1.0)
        pos = m.end()
    if pos < len(text):
        total += _w(text[pos:], 1.0)
    return total


class SVGCanvas:
    """Clean layered SVG builder producing pure-vector PDFs & crisp PNGs via rsvg-convert."""

    def __init__(self, width: float, height: float, bg: str = WHITE):
        self.w = width
        self.h = height
        self.bg = bg
        self.defs: list[str] = []
        self.layers: dict[str, list[str]] = {
            "zones": [],
            "wires_back": [],
            "wires": [],
            "cards": [],
            "ports": [],
            "overlays": [],
        }
        self._init_defs()

    def _init_defs(self) -> None:
        markers = [
            ("arrow-slate", SLATE),
            ("arrow-navy", NAVY),
            ("arrow-teal", TEAL_DARK),
            ("arrow-coral", CORAL),
            ("arrow-muted", SLATE_MID),
        ]
        for mid, col in markers:
            self.defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5.0" '
                f'markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">'
                f'<path d="M 0.8 1.5 L 9.2 5.0 L 0.8 8.5 Q 2.7 5.0 0.8 1.5 Z" fill="{col}"/>'
                f"</marker>"
            )

        grads = [
            ("grad-white", "#FFFFFF", "#FBFDFF"),
            ("grad-navy", "#F7FAFE", "#EDF4FB"),
            ("grad-teal", "#F4FCF9", "#E9F8F3"),
            ("grad-coral", "#FFFBF5", "#FFF3E4"),
            ("grad-out", "#F0F7FC", "#E3EFF8"),
            ("grad-slate", "#FFFFFF", "#F8FAFC"),
        ]
        for gid, c0, c1 in grads:
            self.defs.append(
                f'<linearGradient id="{gid}" x1="0%" y1="0%" x2="0%" y2="100%">'
                f'<stop offset="0%" stop-color="{c0}"/>'
                f'<stop offset="100%" stop-color="{c1}"/>'
                f"</linearGradient>"
            )

    def add(self, layer: str, elem: str) -> None:
        self.layers[layer].append(elem)

    def zone_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        fill: str = SLATE_BG,
        stroke: str = SLATE_LIGHT,
        pill_bg: str = SLATE,
        dashed: bool = False,
        title_pos: str = "top",
    ) -> None:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            "zones",
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash}/>',
        )
        px = x + 12
        py = y + 10 if title_pos == "top" else y + h - 31
        self.pill_badge(
            px, py, title, bg=pill_bg, fg=WHITE,
            subtitle=subtitle, anchor="start", layer="zones",
        )

    def pill_badge(
        self,
        x: float,
        y: float,
        text: str,
        bg: str = NAVY,
        fg: str = WHITE,
        stroke: str = "none",
        font_size: float = 10.0,
        height: float = 21.0,
        subtitle: str = "",
        anchor: str = "start",
        layer: str = "overlays",
    ) -> None:
        pad_x = 10.0
        w_title = measure_text_px(text, font_size, bold=True)
        est_w = w_title + 2 * pad_x
        if subtitle:
            w_sub = measure_text_px(subtitle, font_size - 1.1, bold=False)
            est_w += 18.0 + w_sub
        rx = x if anchor == "start" else (x - est_w if anchor == "end" else x - est_w / 2.0)
        stroke_attr = f' stroke="{stroke}" stroke-width="0.9"' if stroke != "none" else ""
        self.add(
            layer,
            f'<rect x="{rx:.1f}" y="{y:.1f}" width="{est_w:.1f}" height="{height:.1f}" '
            f'rx="6" fill="{bg}"{stroke_attr}/>',
        )
        tx = rx + pad_x
        ty = y + height * 0.68
        if subtitle:
            self.add(
                layer,
                f'<text x="{tx:.1f}" y="{ty:.1f}" font-family="{FONT_SANS}" '
                f'font-size="{font_size:.1f}" font-weight="700" fill="{fg}">'
                f"{rich_svg_text(text)}"
                f'<tspan dx="6" font-weight="400" opacity="0.58" font-size="{font_size - 0.8:.1f}">|</tspan>'
                f'<tspan dx="6" font-weight="500" opacity="0.92" '
                f'font-size="{font_size - 1.1:.1f}">{rich_svg_text(subtitle)}</tspan></text>',
            )
        else:
            tx_c = rx + est_w / 2.0
            self.add(
                layer,
                f'<text x="{tx_c:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
                f'font-size="{font_size:.1f}" font-weight="700" fill="{fg}">'
                f"{rich_svg_text(text)}</text>",
            )

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[tuple[str, str, float, str]] | None = None,
        fill_grad: str = "grad-white",
        border: str = "#CBD5E1",
        rx: float = 8.5,
        chip: tuple[str, str, str] | None = None,
        title_size: float = 11.0,
        title_color: str = INK,
        line_h: float = 13.8,
        stroke_width: float = 1.35,
    ) -> dict[str, tuple[float, float]]:
        self.add(
            "cards",
            f'<rect x="{x + 1.0:.1f}" y="{y + 2.5:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="#0F172A" opacity="0.042"/>',
        )
        self.add(
            "cards",
            f'<rect x="{x + 0.4:.1f}" y="{y + 1.2:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="#0F172A" opacity="0.058"/>',
        )
        self.add(
            "cards",
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="url(#{fill_grad})" stroke="{border}" stroke-width="{stroke_width:.2f}"/>',
        )

        sub_lines = lines or []
        total_h = title_size + len(sub_lines) * line_h
        y0 = y + (h - total_h) / 2.0 + title_size * 0.86
        if chip:
            y0 += 2.2
        tx = x + w / 2.0

        self.add(
            "cards",
            f'<text x="{tx:.1f}" y="{y0:.1f}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="{title_size:.1f}" font-weight="700" '
            f'fill="{title_color}">{rich_svg_text(title)}</text>',
        )
        for i, (txt, col, fsz, weight) in enumerate(sub_lines):
            ly = y0 + (i + 1) * line_h
            self.add(
                "cards",
                f'<text x="{tx:.1f}" y="{ly:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="{fsz:.1f}" font-weight="{weight}" '
                f'fill="{col}">{rich_svg_text(txt)}</text>',
            )

        if chip:
            ctext, cbg, cfg = chip
            cw = measure_text_px(ctext, 8.6, bold=True) + 12.0
            ch = 15.5
            cx = x + w - cw - 6.0
            cy = y - ch * 0.48
            self.add(
                "overlays",
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
                f'rx="4.5" fill="{cbg}" stroke="{cfg}" stroke-width="0.85"/>',
            )
            self.add(
                "overlays",
                f'<text x="{cx + cw / 2.0:.1f}" y="{cy + 10.9:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="8.6" font-weight="700" '
                f'fill="{cfg}">{rich_svg_text(ctext)}</text>',
            )

        return {
            "left": (x, y + h / 2.0),
            "right": (x + w, y + h / 2.0),
            "top": (x + w / 2.0, y),
            "bottom": (x + w / 2.0, y + h),
        }

    def port(self, x: float, y: float, color: str = SLATE, r: float = 2.9) -> None:
        self.add(
            "ports",
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{WHITE}" '
            f'stroke="{color}" stroke-width="1.6"/>',
        )

    def junction(self, x: float, y: float, color: str = SLATE, r: float = 3.2) -> None:
        self.add(
            "ports",
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{color}" '
            f'stroke="{WHITE}" stroke-width="1.2"/>',
        )

    def bezier(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        color: str = SLATE,
        marker: str = "arrow-slate",
        width: float = 1.75,
        dashed: str = "",
        tension: float = 0.48,
        halo: bool = True,
        halo_color: str = WHITE,
        start_port: bool = True,
        layer: str = "wires",
    ) -> None:
        x0, y0 = p0
        x1, y1 = p1
        dx = (x1 - x0) * tension
        if abs(dx) < 20:
            dx = math.copysign(20, x1 - x0) if x1 != x0 else 20
        c0 = (x0 + dx, y0)
        c1 = (x1 - dx, y1)
        d = f"M {x0:.1f} {y0:.1f} C {c0[0]:.1f} {c0[1]:.1f}, {c1[0]:.1f} {c1[1]:.1f}, {x1:.1f} {y1:.1f}"
        self._stroke_path(d, color, marker, width, dashed, halo, halo_color, layer)
        if start_port:
            self.port(x0, y0, color=color, r=2.9)

    def ortho_rounded(
        self,
        pts: list[tuple[float, float]],
        color: str = SLATE,
        marker: str = "arrow-slate",
        width: float = 1.75,
        radius: float = 10.0,
        dashed: str = "",
        halo: bool = True,
        halo_color: str = WHITE,
        start_port: bool = False,
        layer: str = "wires",
    ) -> None:
        assert len(pts) >= 2
        segs = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for i in range(1, len(pts) - 1):
            px, py = pts[i - 1]
            cx, cy = pts[i]
            nx, ny = pts[i + 1]
            v1x, v1y = cx - px, cy - py
            v2x, v2y = nx - cx, ny - cy
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            r = min(radius, l1 / 2.2, l2 / 2.2)
            if r > 0.5 and l1 > 0 and l2 > 0:
                ax, ay = cx - v1x / l1 * r, cy - v1y / l1 * r
                bx, by = cx + v2x / l2 * r, cy + v2y / l2 * r
                segs.append(f"L {ax:.1f} {ay:.1f} Q {cx:.1f} {cy:.1f} {bx:.1f} {by:.1f}")
            else:
                segs.append(f"L {cx:.1f} {cy:.1f}")
        segs.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")
        d = " ".join(segs)
        self._stroke_path(d, color, marker, width, dashed, halo, halo_color, layer)
        if start_port:
            self.port(pts[0][0], pts[0][1], color=color, r=2.9)

    def _stroke_path(
        self,
        d: str,
        color: str,
        marker: str,
        width: float,
        dashed: str,
        halo: bool,
        halo_color: str,
        layer: str,
    ) -> None:
        if halo:
            self.add(
                layer,
                f'<path d="{d}" fill="none" stroke="{halo_color}" '
                f'stroke-width="{width + 3.4:.2f}" stroke-linecap="round" '
                f'stroke-linejoin="round" opacity="0.93"/>',
            )
        dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
        mk_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            layer,
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash_attr}{mk_attr}/>',
        )

    def wire_tag(
        self,
        x: float,
        y: float,
        text: str,
        fg: str = SLATE,
        bg: str = WHITE,
        border: str = "none",
        font_size: float = 8.4,
        bold: bool = True,
    ) -> None:
        tw = measure_text_px(text, font_size, bold=bold) + 12.0
        th = 16.0
        b_attr = f' stroke="{border}" stroke-width="0.75"' if border != "none" else ""
        self.add(
            "overlays",
            f'<rect x="{x - tw / 2.0:.1f}" y="{y - th / 2.0:.1f}" width="{tw:.1f}" height="{th:.1f}" '
            f'rx="4.5" fill="{bg}"{b_attr}/>',
        )
        fw = "700" if bold else "500"
        self.add(
            "overlays",
            f'<text x="{x:.1f}" y="{y + 3.0:.1f}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="{font_size:.1f}" font-weight="{fw}" '
            f'fill="{fg}">{rich_svg_text(text)}</text>',
        )

    def render_svg(self) -> str:
        body_parts = []
        for lname in ("zones", "wires_back", "wires", "cards", "ports", "overlays"):
            if self.layers[lname]:
                body_parts.append(
                    f'  <g id="{lname}">\n    ' + "\n    ".join(self.layers[lname]) + "\n  </g>"
                )
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n'
            f'  <defs>\n    ' + "\n    ".join(self.defs) + "\n  </defs>\n"
            f'  <rect width="100%" height="100%" fill="{self.bg}"/>\n'
            + "\n".join(body_parts)
            + "\n</svg>\n"
        )

    def save_all(self, out_dirs: list[Path], stem: str = "fig_hspe_architecture") -> None:
        svg_text = self.render_svg()
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            svg_path = d / f"{stem}.svg"
            pdf_path = d / f"{stem}.pdf"
            png_path = d / f"{stem}.png"
            svg_path.write_text(svg_text, encoding="utf-8")
            subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
            subprocess.run(["rsvg-convert", "-f", "png", "-w", "2400", "-o", str(png_path), str(svg_path)], check=True)


def build_diagram(out_dirs: list[Path]) -> None:
    W, H = 1188.0, 444.0
    cv = SVGCanvas(W, H, bg=WHITE)

    # Exact row centerlines for dead-level sub-pixel connector alignment
    R1_CY = 122.0
    R2_CY = 236.0
    R3_CY = 356.0
    MID_12 = 0.5 * (R1_CY + R2_CY)  # 179.0

    def c_y(cy: float, h: float) -> float:
        return cy - h / 2.0

    # Top-Right Compact Legend Strip (cleanly above Zones II & III)
    lx, ly = 630.0, 17.0
    legend_items = [
        (0,   SLATE,     "arrow-slate", "",    "Spectral / Feature Flow"),
        (165, TEAL_DARK, "arrow-teal",  "",    "Phase / Aux Cues"),
        (308, CORAL,     "arrow-coral", "5,3", "Offline vs. Causal Branch"),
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
            f'<text x="{x0 + 26}" y="{ly + 3.4}" font-family="{FONT_SANS}" '
            f'font-size="8.9" font-weight="600" fill="{col}">{rich_svg_text(lbl)}</text>',
        )

    # Three Disjoint Stage Zones
    cv.zone_rect(
        176, 32, 412, 396,
        title="I. Multi-Res Complex Frontend",
        subtitle="32.7–2134 Hz · B=36",
        fill=TEAL_TINT, stroke=TEAL_BORDER, pill_bg=TEAL,
    )
    cv.zone_rect(
        616, 32, 286, 266,
        title="II. NCHWc-ReLU Backbone",
        subtitle="C=24 AVX2",
        fill=NAVY_TINT, stroke="#BFD7EE", pill_bg=NAVY,
    )
    cv.zone_rect(
        938, 32, 238, 396,
        title="III. Pitch & Confidence Heads",
        fill=SLATE_BG, stroke="#BFD7EE", pill_bg=NAVY, dashed=True,
    )

    # Column 1: 16 kHz Audio Input (centered between STFT and Phase rows)
    cv.card(
        14, c_y(MID_12, 86), 132, 86,
        title="16 kHz Audio",
        lines=[
            ("Hop 160 (10 ms)", TEXT_MUTED, 9.2, "500"),
            ("100 Hz native grid", NAVY, 9.2, "600"),
            ("Zero-lag centered", SLATE_MID, 8.6, "500"),
        ],
        fill_grad="grad-white", border="#94A3B8", rx=14,
        chip=("16 kHz", WHITE, SLATE),
    )

    # Stage I: STFT, Phase Coherence, Harmonic-Valley Stack, and Aux Cues
    cv.card(
        192, c_y(R1_CY, 80), 178, 80,
        title="3-Win Factored STFT",
        lines=[
            ("30 / 60 / 120 ms Hann", INK, 9.2, "500"),
            ("RMS-Norm Log-Mag", TEAL_DARK, 9.2, "600"),
            ("3 × 286 log-freq bins", SLATE_MID, 8.6, "500"),
        ],
        fill_grad="grad-white", border=TEAL_BORDER,
        chip=("3×STFT", WHITE, TEAL_DARK),
    )
    cv.card(
        192, c_y(R2_CY, 80), 178, 80,
        title="Phase Coherence & IFD",
        lines=[
            ("60 ms rotated cross-spec", INK, 9.0, "500"),
            ("Zero atan2 · strict [−1, 1]", SLATE_MID, 8.6, "500"),
            ("Shift-equivariant log-*f*", TEAL_DARK, 9.0, "600"),
        ],
        fill_grad="grad-white", border=TEAL_BORDER,
        chip=("Re / Im", WHITE, TEAL_DARK),
    )
    cv.card(
        402, c_y(MID_12, 194), 170, 194,
        title="Harmonic–Valley Stack",
        lines=[
            ("Exact integer bin slices", INK, 9.1, "600"),
            ("(0.0–2.2 c alignment)", SLATE_MID, 8.6, "500"),
            ("11 mag: *h* ∈ {0.5, 1, 1.5,", TEXT_MUTED, 8.7, "500"),
            ("2, 2.5, 3, 4, 5, 6, 7, 8}", TEXT_MUTED, 8.7, "500"),
            ("5 phase: *h* ∈ {0.5, 1..4}", TEXT_MUTED, 8.7, "500"),
            ("Zero-multiply gather-free", TEAL_DARK, 9.0, "600"),
        ],
        fill_grad="grad-teal", border=TEAL,
        chip=("43×219×*T*", TEAL_SOFT, TEAL_DARK),
        line_h=16.5,
    )
    cv.card(
        192, c_y(R3_CY, 76), 380, 76,
        title="11-d Auxiliary Acoustic Cues",
        lines=[
            ("3× Frame Log-RMS  ·  3× Spectral Flatness", TEAL_DARK, 9.1, "600"),
            ("3× Sub-Band (<0.3 / 0.3–1.5 / >1.5 kHz)  ·  2× Weighted Coherence", TEXT_MUTED, 8.7, "500"),
        ],
        fill_grad="grad-white", border=TEAL_BORDER,
        line_h=15.0,
    )

    # Stage II: NCHWc-ReLU Harmo-Temporal Backbone + Offline / Causal Branch
    cv.card(
        632, c_y(R1_CY, 84), 254, 84,
        title="Stem + 6× Harmo-Temporal TCN + FiLM",
        lines=[
            ("DW-Freq (*k*∈{5,7}, octave *d*_{f}=36 on blk 2,5)", INK, 8.8, "500"),
            ("DW-Time (*d*_{t}∈{1,1,2,4,8,2}) + 1×1 PW + ReLU", TEXT_MUTED, 8.8, "500"),
            ("Mid-backbone Temporal Context FiLM (blk 4)", NAVY, 8.9, "600"),
        ],
        fill_grad="grad-navy", border=NAVY_BORDER,
        chip=("TimeSym / Causal", WHITE, NAVY),
        title_size=10.4, line_h=13.5,
    )
    cv.card(
        632, c_y(R2_CY + 4, 82), 134, 82,
        title="Freq-Sub. BiGRU",
        lines=[
            ("4× pool → 2×96h", INK, 8.7, "500"),
            ("Offline (tcn_bigru)", SLATE_MID, 8.6, "500"),
            ("586k · 65.7× RT", CORAL_DARK, 9.0, "700"),
        ],
        fill_grad="grad-coral", border=CORAL_BORDER,
        chip=("Offline", CORAL_SOFT, CORAL_DARK),
        title_size=10.2,
    )
    cv.card(
        776, c_y(R2_CY + 4, 82), 110, 82,
        title="Causal GRU",
        lines=[
            ("4× pool → 1×64h", INK, 8.5, "500"),
            ("40 ms · B=24 fused", SLATE_MID, 8.2, "500"),
            ("123k · 271× RT", TEAL_DARK, 8.9, "700"),
        ],
        fill_grad="grad-teal", border=TEAL_BORDER,
        chip=("Live", TEAL_SOFT, TEAL_DARK),
        title_size=10.2,
    )

    # Stage III: Dual Pitch & Confidence Heads + Output Card
    cv.card(
        952, c_y(R1_CY, 84), 198, 84,
        title="3-Bin Log-Hz Pitch Head",
        lines=[
            ("Proj 24→8 + 1×1 → 219 logits", INK, 8.9, "500"),
            ("Local softmax (±1 bin, 33.3 c)", TEXT_MUTED, 8.7, "500"),
            ("75.5% <10 c · 0.20/0.11% Oct", NAVY, 9.0, "700"),
        ],
        fill_grad="grad-out", border=NAVY, stroke_width=1.45,
        chip=("*f*_{0} (Hz)", WHITE, NAVY),
        title_size=10.6,
    )
    cv.card(
        952, c_y(R2_CY + 4, 86), 198, 86,
        title="Multi-Cue Confidence TCN",
        lines=[
            ("Attn+Max Proj · Ent · Margin", INK, 8.9, "500"),
            ("Oct/5th Comp + 11 Aux Cues", TEXT_MUTED, 8.7, "500"),
            ("3-lyr 1D TCN (32 ch) + Platt", TEAL_DARK, 9.0, "700"),
        ],
        fill_grad="grad-white", border=TEAL, stroke_width=1.4,
        chip=("Conf [0,1]", TEAL_SOFT, TEAL_DARK),
        title_size=10.4,
    )

    # Output Card styled with subtle soft gradient and navy pill badge
    ox, oy, ow, oh = 952.0, c_y(R3_CY, 76), 198.0, 76.0
    cv.add(
        "cards",
        f'<rect x="{ox + 1.0:.1f}" y="{oy + 2.5:.1f}" width="{ow:.1f}" height="{oh:.1f}" rx="9.5" fill="#0F172A" opacity="0.05"/>',
    )
    cv.add(
        "cards",
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{ow:.1f}" height="{oh:.1f}" rx="9.5" '
        f'fill="url(#grad-out)" stroke="{NAVY}" stroke-width="1.5"/>',
    )
    ocx = ox + ow / 2.0
    cv.add(
        "cards",
        f'<text x="{ocx:.1f}" y="{oy + 24:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="10.7" font-weight="700" fill="{INK}">100 Hz Output: (*t*, *f*_{{0}}, conf)</text>'
        .replace("*t*", '<tspan font-style="italic">t</tspan>')
        .replace("*f*_{0}", '<tspan font-style="italic">f</tspan><tspan dy="2.4" font-size="73%">0</tspan><tspan dy="-2.4" font-size="100%">&#8203;</tspan>'),
    )
    cv.add(
        "cards",
        f'<text x="{ocx:.1f}" y="{oy + 40:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="8.6" font-weight="600" fill="{TEXT_MUTED}">Self-contained ONNX · Zero PyTorch</text>',
    )
    cv.pill_badge(
        ocx, oy + 49.0, "4.49 MB Offline  ·  0.97 MB Live",
        bg=NAVY, fg=WHITE, font_size=8.4, height=19.0, anchor="middle", layer="cards",
    )

    # =========================================================================
    # Smooth Vector Connections (Beziers, Rounded Elbows,
    # Port Sockets, White Crossing Halos & Clean Wire Tags)
    # =========================================================================

    # 1. Audio -> STFT (upper Bezier) & Phase Coherence (lower Bezier)
    cv.bezier((146, MID_12 - 12), (190, R1_CY), color=SLATE, marker="arrow-slate", start_port=True)
    cv.bezier((146, MID_12 + 12), (190, R2_CY), color=TEAL_DARK, marker="arrow-teal", start_port=True)

    # 2. STFT & Phase -> Harmonic-Valley Stack (dead-level!)
    cv.bezier((370, R1_CY), (400, R1_CY), color=SLATE, marker="arrow-slate", start_port=True, halo_color=TEAL_TINT)
    cv.bezier((370, R2_CY), (400, R2_CY), color=TEAL_DARK, marker="arrow-teal", start_port=True, halo_color=TEAL_TINT)

    # 3. Phase -> 11-d Aux Cues (crisp straight vertical arrow, plus STFT loudness feed via subtle side elbow)
    cv.ortho_rounded(
        [(281, R2_CY + 40), (281, R3_CY - 40)],
        color=TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False,
    )

    # 4. Harmonic-Valley Stack -> TCN Backbone (dead-level!)
    cv.bezier((572, R1_CY), (630, R1_CY), color=SLATE, marker="arrow-slate", width=1.9, start_port=True)

    # 5. TCN Backbone -> Offline BiGRU (left) & Causal GRU (right)
    cv.ortho_rounded(
        [(699, R1_CY + 42), (699, R2_CY + 4 - 43)],
        color=CORAL, marker="arrow-coral", width=1.7, dashed="5,3", start_port=True, halo=False,
    )
    cv.ortho_rounded(
        [(831, R1_CY + 42), (831, R2_CY + 4 - 43)],
        color=TEAL_DARK, marker="arrow-teal", width=1.7, dashed="5,3", start_port=True, halo=False,
    )

    # 6. Offline BiGRU & Causal GRU -> Unified Gutter Rail (x=912) -> Pitch & Confidence Heads
    # Clean rounded bus sitting neatly along y=308 just beneath Stage II (y=298)
    cv.ortho_rounded(
        [(699, R2_CY + 4 + 41), (699, 308), (912, 308), (912, R1_CY), (950, R1_CY)],
        color=SLATE, marker="arrow-slate", width=1.8, radius=10.0, start_port=True,
    )
    cv.ortho_rounded(
        [(831, R2_CY + 4 + 41), (831, 308)],
        color=TEAL_DARK, marker="", width=1.7, dashed="5,3", start_port=True, halo=False,
    )
    cv.junction(831, 308, color=SLATE)
    # Branch from gutter rail x=912 straight into Confidence TCN (upper port y=224)
    cv.ortho_rounded(
        [(912, 224), (950, 224)],
        color=SLATE, marker="arrow-slate", width=1.75, start_port=False, halo=True,
    )
    cv.junction(912, 224, color=SLATE)

    # 7. 11-d Auxiliary Acoustic Cues -> Confidence TCN (clean bottom rail y=356 -> x=924 -> y=256)
    cv.ortho_rounded(
        [(572, R3_CY), (924, R3_CY), (924, 256), (950, 256)],
        color=TEAL_DARK, marker="arrow-teal", width=1.75, radius=10.0, start_port=True,
    )
    cv.wire_tag(
        754, R3_CY, "11-d Loudness, Flatness, Band & Phase Cues",
        fg=TEAL_DARK, bg=WHITE, border=TEAL_BORDER, font_size=8.3,
    )

    # 8. Pitch Head -> Confidence Head (vertical stats feed: entropy, margin, oct/5th competition)
    cv.ortho_rounded(
        [(1051, R1_CY + 42), (1051, R2_CY + 4 - 45)],
        color=TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False,
    )
    cv.wire_tag(1106, 179, "Ent / Oct", fg=TEAL_DARK, bg=SLATE_BG, font_size=7.9)

    # 9. Confidence Head -> 100 Hz Output (straight vertical)
    cv.ortho_rounded(
        [(1051, R2_CY + 4 + 43), (1051, R3_CY - 40)],
        color=NAVY, marker="arrow-navy", width=1.9, start_port=True, halo=False,
    )

    # 10. Pitch Head -> 100 Hz Output (clean outer right rounded rail inside Stage III)
    cv.ortho_rounded(
        [(1150, R1_CY), (1164, R1_CY), (1164, R3_CY), (1152, R3_CY)],
        color=NAVY, marker="arrow-navy", width=1.9, radius=9.0, start_port=True, halo_color=SLATE_BG,
    )

    cv.save_all(out_dirs, stem="fig_hspe_architecture")
    print("[arch] Generated pure-vector fig_hspe_architecture.{pdf,svg,png}")


if __name__ == "__main__":
    build_diagram([Path("paper/manuscript/figures"), Path("docs/figures"), Path("paper/figures")])
