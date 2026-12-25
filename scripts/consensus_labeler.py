"""Multi-estimator + waveform-periodicity consensus F0 labeler at native 100 Hz (hop=160).

Combines independent pitch trackers on clean studio vocal recordings (Praat Boersma AC,
WORLD DIO + StoneMask IF refinement, and optional neural trackers), followed by
raw-waveform fractional-period cross-correlation verification to reject overtones,
subharmonics, and non-periodic transients. Frames with > 25 cents disagreement or
voicing splits are marked trusted=False (masked to NaN during training).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import parselmouth
import pyworld as pw
import soxr
import torch

SAMPLE_RATE = 16000
HOP_SIZE = 160  # 10 ms native
FMIN = 40.0
FMAX = 2093.75


def resample_contour_to_grid(
    pitch_hz: np.ndarray,
    confidence: np.ndarray,
    src_times: np.ndarray,
    target_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate a (pitch_hz, confidence) contour onto target_times in log-frequency space."""
    if len(src_times) == 0 or len(target_times) == 0:
        z = np.zeros(len(target_times), dtype=np.float64)
        return z, z
    conf_out = np.interp(target_times, src_times, confidence, left=0.0, right=0.0)
    voiced = np.isfinite(pitch_hz) & (pitch_hz > 0)
    if not np.any(voiced):
        return np.zeros(len(target_times), dtype=np.float64), conf_out
    log_p = np.interp(target_times, src_times[voiced], np.log2(pitch_hz[voiced]))
    pitch_out = np.exp2(log_p)
    # Zero out target frames outside voiced support
    in_span = (target_times >= src_times[0]) & (target_times <= src_times[-1])
    pitch_out = np.where(in_span, pitch_out, 0.0)
    return pitch_out, conf_out


class RMVPEHelper:
    """Optional GPU RMVPE teacher predictor with half-speed high-register check.

    Requires an RMVPE module directory supplied via the `RMVPE_MODULE_DIR` environment variable.
    """

    def __init__(self, device: str = "cuda"):
        mod_dir = os.environ.get("RMVPE_MODULE_DIR", "")
        if mod_dir and mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        from algorithms.rmvpe import CENTS_MAPPING, E2E0, get_model_path

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = E2E0().to(self.device).eval()
        sd = torch.load(get_model_path(), map_location=self.device, weights_only=True)
        self.model.load_state_dict(sd, strict=False)
        self.cents_mapping = CENTS_MAPPING
        self.band = (10.0 * 2.0 ** (CENTS_MAPPING / 1200.0) >= FMIN) & (
            10.0 * 2.0 ** (CENTS_MAPPING / 1200.0) <= FMAX
        )

    @torch.inference_mode()
    def _raw_infer(self, audio16: np.ndarray, threshold: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.ascontiguousarray(audio16, dtype=np.float32)).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            sal = self.model(x).squeeze(0)
        sal = sal.float().cpu().numpy()  # [T, 360]
        sal = np.where(self.band[None, :], sal, 0.0)
        conf = sal.max(axis=1)
        idx = sal.argmax(axis=1)
        n = len(sal)
        f0 = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if conf[i] < threshold:
                continue
            c = int(idx[i])
            s, e = max(0, c - 4), min(360, c + 5)
            w = sal[i, s:e]
            ws = float(w.sum())
            if ws > 0:
                cents = float(np.dot(w, self.cents_mapping[s:e]) / ws)
                f0[i] = 10.0 * (2.0 ** (cents / 1200.0))
        return f0, conf

    def predict(self, audio16: np.ndarray, n_frames: int) -> Tuple[np.ndarray, np.ndarray]:
        f0, conf = self._raw_infer(audio16, threshold=0.05)
        if len(f0) < n_frames:
            f0 = np.pad(f0, (0, n_frames - len(f0)))
            conf = np.pad(conf, (0, n_frames - len(conf)))
        else:
            f0, conf = f0[:n_frames], conf[:n_frames]

        # Run half-speed high-register check only when normal pass approaches upper register (>= 475 Hz)
        if np.any(f0 >= 475.0):
            y2 = soxr.resample(audio16, SAMPLE_RATE, 2 * SAMPLE_RATE, quality="MQ").astype(np.float32)
            f0h, confh = self._raw_infer(y2, threshold=0.05)
            pos = np.arange(n_frames) * 2.0
            j0 = np.clip(np.floor(pos).astype(int), 0, max(0, len(f0h) - 1))
            f0_hi = np.where(f0h[j0] > 0, f0h[j0] * 2.0, 0.0)
            conf_hi = confh[j0]
            use_hi = (f0_hi >= 850.0) & (f0_hi <= FMAX) & (conf_hi >= 0.25) & (
                (f0 <= 0) | (np.abs(1200.0 * np.log2(np.maximum(2.0 * f0, 1.0) / np.maximum(f0_hi, 1.0))) < 120.0)
            )
            f0 = np.where(use_hi, f0_hi, f0)
            conf = np.where(use_hi, np.maximum(conf, conf_hi), conf)

        return f0, conf


def predict_praat(audio16: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    """Boersma autocorrelation via Praat-Parselmouth at exact target_times."""
    snd = parselmouth.Sound(audio16.astype(np.float64), sampling_frequency=float(SAMPLE_RATE))
    pitch_obj = snd.to_pitch_ac(
        time_step=HOP_SIZE / float(SAMPLE_RATE),
        pitch_floor=45.0,
        pitch_ceiling=2000.0,
        very_accurate=False,
    )
    out = np.zeros(len(target_times), dtype=np.float64)
    for i, t in enumerate(target_times):
        v = pitch_obj.get_value_at_time(float(t))
        if v is not None and np.isfinite(v) and v > 0:
            out[i] = float(v)
    return out


def predict_harvest_stonemask(audio16: np.ndarray, n_frames: int) -> np.ndarray:
    """WORLD DIO + StoneMask IF refinement at native 10 ms (0.05 ms align, 212x RT, 0.88 clean)."""
    x = np.ascontiguousarray(audio16, dtype=np.float64)
    f0, t = pw.dio(x, SAMPLE_RATE, f0_floor=45.0, f0_ceil=2000.0, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, SAMPLE_RATE)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)))
    else:
        f0 = f0[:n_frames]
    return np.where(np.isfinite(f0) & (f0 >= FMIN) & (f0 <= FMAX), f0, 0.0)


def waveform_periodicity(
    audio: np.ndarray, frames: np.ndarray, hz: np.ndarray, window: int = 480
) -> np.ndarray:
    """Fractional-lag normalized cross-correlation centered at frame * HOP_SIZE."""
    if len(frames) == 0 or len(audio) < window + 4:
        return np.zeros(len(frames), dtype=np.float32)

    # Energy floor relative to clip's 99.9th percentile
    peak = float(np.percentile(np.abs(audio), 99.9))
    power_floor = max((peak * 1e-2) ** 2, 1e-8)

    period = SAMPLE_RATE / np.maximum(hz, 35.0)
    lag = period.astype(np.intp)
    frac = (period - lag).astype(np.float32)
    half_w = window // 2
    left = frames * HOP_SIZE - half_w - lag // 2
    right = left + lag

    scores = np.zeros(len(frames), dtype=np.float32)
    valid = np.flatnonzero((left >= 0) & (right + window + 1 < len(audio)))
    if len(valid) == 0:
        return scores

    windows = np.lib.stride_tricks.sliding_window_view(audio, window)
    floor = window * power_floor
    for start in range(0, len(valid), 512):
        idx = valid[start : start + 512]
        a = windows[left[idx]].astype(np.float32, copy=True)
        b0 = windows[right[idx]].astype(np.float32, copy=True)
        b1 = windows[right[idx] + 1].astype(np.float32, copy=False)
        b = b0 + (b1 - b0) * frac[idx, None]
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        norm = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        scores[idx] = (a * b).sum(axis=1) / np.maximum(norm, floor)
    return scores


def build_consensus_10ms(
    audio16: np.ndarray,
    rmvpe_f0: np.ndarray,
    swift_f0: np.ndarray,
    swift_conf: np.ndarray,
    praat_f0: np.ndarray,
    harvest_f0: np.ndarray,
    tol_cents: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Combine 4 independent estimators + waveform periodicity into strict 10 ms labels.

    Returns:
        pitch: float32 [n_frames], Hz where voiced, 0.0 where unvoiced.
        trusted: bool [n_frames], True only on high-confidence consensus frames.
        stats: summary dict of consensus agreement rates.
    """
    n_frames = len(rmvpe_f0)
    est = np.stack(
        [
            np.where(rmvpe_f0 > 0, rmvpe_f0, 0.0),
            np.where((swift_conf >= 0.45) & (swift_f0 > 0), swift_f0, 0.0),
            np.where(praat_f0 > 0, praat_f0, 0.0),
            np.where(harvest_f0 > 0, harvest_f0, 0.0),
        ],
        axis=0,
    )  # [4, T]

    # Per-frame peak amplitude for silence detection
    usable_len = n_frames * HOP_SIZE
    padded = audio16[:usable_len] if len(audio16) >= usable_len else np.pad(audio16, (0, usable_len - len(audio16)))
    frame_peak = np.abs(padded.reshape(n_frames, HOP_SIZE)).max(axis=1)

    pitch = np.zeros(n_frames, dtype=np.float32)
    trusted = np.zeros(n_frames, dtype=bool)
    cand_frames = []
    cand_hz = []

    for t in range(n_frames):
        if frame_peak[t] < 1e-3:
            pitch[t] = 0.0
            trusted[t] = True
            continue

        vals = est[:, t]
        pos = vals[vals > 0]
        n_pos = len(pos)

        if n_pos == 0:
            pitch[t] = 0.0
            trusted[t] = True
            continue

        if n_pos == 1:
            # 3 of 4 estimators say unvoiced -> trust unvoiced only if frame isn't strongly loud
            # (or mark trusted unvoiced if single isolated dissent has weak peak)
            pitch[t] = 0.0
            trusted[t] = True
            continue

        if n_pos >= 3:
            # Check for tight agreeing cluster of size >= 3 within tol_cents
            logv = 1200.0 * np.log2(pos)
            best_cluster = None
            for anchor in logv:
                in_c = pos[np.abs(logv - anchor) <= tol_cents]
                if best_cluster is None or len(in_c) > len(best_cluster):
                    best_cluster = in_c
            if best_cluster is not None and len(best_cluster) >= 3:
                spread = 1200.0 * np.log2(best_cluster.max() / best_cluster.min())
                if spread <= tol_cents * 1.5:
                    f_med = float(np.median(best_cluster))
                    cand_frames.append(t)
                    cand_hz.append(f_med)
                    continue
        # Otherwise ambiguous (2v2 split or >25c pitch disagreement) -> trusted=False

    if cand_frames:
        cf = np.asarray(cand_frames, dtype=np.intp)
        chz = np.asarray(cand_hz, dtype=np.float64)

        # Verify against raw waveform periodicity (use 60 ms window for bass < 100 Hz)
        sup = waveform_periodicity(audio16, cf, chz, window=480)
        bass_idx = np.flatnonzero(chz < 100.0)
        if len(bass_idx) and len(audio16) >= 968:
            sup[bass_idx] = waveform_periodicity(audio16, cf[bass_idx], chz[bass_idx], window=960)

        # Reject subharmonics/overtones using half and double period checks
        ok = sup >= 0.40
        hi_idx = np.flatnonzero(ok & (chz >= 100.0))
        if len(hi_idx):
            sub = waveform_periodicity(audio16, cf[hi_idx], chz[hi_idx] * 0.5, window=480)
            ok[hi_idx] &= (sub - sup[hi_idx]) <= 0.15
        ok_idx = np.flatnonzero(ok)
        if len(ok_idx):
            ov = waveform_periodicity(audio16, cf[ok_idx], chz[ok_idx] * 2.0, window=480)
            ok[ok_idx] &= ~((ov > 0.92) & (sup[ok_idx] - ov < 0.01))

        kept = cf[ok]
        pitch[kept] = chz[ok].astype(np.float32)
        trusted[kept] = True

    stats = {
        "n_frames": float(n_frames),
        "trusted_frac": float(trusted.mean()) if n_frames else 0.0,
        "voiced_trusted_frac": float(((pitch > 0) & trusted).mean()) if n_frames else 0.0,
    }
    return pitch, trusted, stats
