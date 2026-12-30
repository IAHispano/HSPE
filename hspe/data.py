"""Unified multi-corpus loader with native 10 ms label resampling & exact resampling pitch-shift.

Handles both:
  - Legacy 16 ms (hop=256) speech/EGG and music corpora
  - Native 10 ms (hop=160) curated singing & synthetic corpora (VocalSet, GTSinger, SynthSing)

Key features:
  1. Zero-lag continuous log-frequency interpolation onto exact 10 ms centers (k * 160 / 16000)
     with clean NaN masking across voiced/unvoiced or untrusted boundaries.
  2. On-the-fly Exact Resampling Pitch-Shift (rate alpha in [0.72, 1.42]):
     resampling audio by alpha multiplies every harmonic AND ground-truth f0 by exact alpha
     with zero vocoder artifacts — massively expanding bass & soprano/whistle coverage!
  3. Longer chunks (default 1.6 s) + 2.0 s pre-context so TCN/BiGRU learns reverb decay
     rejection and phrase-level continuity.
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.utils.data import DataLoader, Dataset

from .augment import (
    SALT_CHUNK,
    SALT_PERM,
    SALT_PSHIFT,
    SALT_SHUFFLE,
    SOURCE_SLOTS,
    draw_augmentation,
    item_seed,
)
from .features import C1_HZ, DEFAULT_HOP_SIZE, SAMPLE_RATE

# Preset corpus mixes (strictly disjoint from held-out evaluation corpora)
CORPORA_BASE = (
    ("MDBStemSynth", 0.35),
    ("NSynth", 0.15),
    ("PTDB", 0.1667),
    ("MOCHA", 0.1667),
    ("CMUArctic", 0.1667),
)

CORPORA_FULL = (
    # Speech + EGG (~36%)
    ("PTDB", 0.12),
    ("MOCHA", 0.12),
    ("CMUArctic", 0.12),
    # Real solo singing (~29%: VocalSet + GTSinger across 9 langs & 6 techniques!)
    ("VocalSet", 0.13),
    ("GTSinger", 0.16),
    # Exact-F0 synthetic singing & extreme registers (34-2070 Hz, vibrato, breathy, missing-f0) (~13%)
    ("SynthSing", 0.13),
    # Instruments & music stems (~22%)
    ("MDBStemSynth", 0.14),
    ("NSynth", 0.08),
)


def resample_labels_continuous(
    src_pitch: np.ndarray,
    src_trusted: np.ndarray,
    src_hop: int,
    target_times_orig: np.ndarray,
    fmin: float,
    fmax: float,
    pitch_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample source pitch/trusted labels at exact continuous timestamps in original audio.

    Args:
        src_pitch: [M] float32 Hz (0 where unvoiced)
        src_trusted: [M] bool
        src_hop: source frame hop in samples (256 for legacy 16 ms corpora, 160 for native 10 ms)
        target_times_orig: [T] float64 timestamps (seconds) in original clip time
        fmin, fmax: valid model pitch range (Hz)
        pitch_scale: exact frequency multiplier from resampling pitch-shift

    Returns:
        pitch: [T] float32 (NaN=unknown/masked, 0.0=unvoiced, >0=Hz)
        voiced: [T] float32 (0.0 or 1.0 periodicity guide for voiced_power)
    """
    M = len(src_pitch)
    T = len(target_times_orig)
    pitch_out = np.full(T, np.nan, dtype=np.float32)
    voiced_out = np.zeros(T, dtype=np.float32)
    if M == 0 or T == 0:
        return pitch_out, voiced_out

    dt = src_hop / float(SAMPLE_RATE)
    pos = target_times_orig / dt  # fractional source frame indices
    in_bounds = (pos >= -0.5) & (pos <= M - 0.5)
    pos_c = np.clip(pos, 0.0, max(0, M - 1))

    i0 = np.floor(pos_c).astype(np.intp)
    i1 = np.minimum(i0 + 1, M - 1)
    w = (pos_c - i0).astype(np.float64)

    p0 = src_pitch[i0].astype(np.float64)
    p1 = src_pitch[i1].astype(np.float64)
    t0 = src_trusted[i0].astype(bool)
    t1 = src_trusted[i1].astype(bool)
    v0 = p0 > 0.0
    v1 = p1 > 0.0

    # Nearest frame index for clean snapping when close to exact frame center
    near = np.where(w < 0.5, i0, i1)
    p_near = src_pitch[near].astype(np.float64)
    t_near = src_trusted[near].astype(bool)
    v_near = p_near > 0.0
    voiced_out = np.where(in_bounds & v_near, 1.0, 0.0).astype(np.float32)

    # Case 1: Both neighbors voiced & trusted & smooth (< 200c jump) -> exact log-linear interp!
    both_v = in_bounds & v0 & v1 & t0 & t1
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = np.abs(1200.0 * np.log2(np.where(both_v, p1 / np.maximum(p0, 1e-6), 1.0)))
    smooth_v = both_v & (jump <= 200.0)
    if np.any(smooth_v):
        lp = (1.0 - w[smooth_v]) * np.log(p0[smooth_v]) + w[smooth_v] * np.log(p1[smooth_v])
        hz = np.exp(lp) * pitch_scale
        valid_rng = (hz >= fmin) & (hz <= fmax)
        idx = np.flatnonzero(smooth_v)
        pitch_out[idx[valid_rng]] = hz[valid_rng].astype(np.float32)

    # Case 2: Both neighbors unvoiced & trusted -> cleanly unvoiced (0.0)
    both_u = in_bounds & (~v0) & (~v1) & t0 & t1
    pitch_out[both_u] = 0.0

    # Case 3: Close to an exact frame center (w <= 0.2 or w >= 0.8) on a trusted frame
    # (preserves exact native 10 ms labels with w=0.0 without dropping boundary frames!)
    close_center = in_bounds & ((w <= 0.2) | (w >= 0.8)) & (~smooth_v) & (~both_u) & t_near
    if np.any(close_center):
        idx = np.flatnonzero(close_center)
        pn = p_near[idx] * pitch_scale
        unv = ~v_near[idx]
        in_rng = v_near[idx] & (pn >= fmin) & (pn <= fmax)
        pitch_out[idx[unv]] = 0.0
        pitch_out[idx[in_rng]] = pn[in_rng].astype(np.float32)

    return pitch_out, voiced_out


class AudioDataset:
    def __init__(self, path: Path):
        self.dir = Path(path)
        self.name = self.dir.name
        self.indices = sorted(int(p.stem) for p in (self.dir / "audio").glob("*.flac"))
        # Cache frame counts & detect native hop size from first label
        self.default_hop = 256
        if self.indices:
            with np.load(self.dir / "labels" / f"{self.indices[0]:07d}.npz", allow_pickle=False) as z:
                if "hop_size" in z.files:
                    self.default_hop = int(z["hop_size"])

    def __len__(self) -> int:
        return len(self.indices)

    def load_labels(self, idx: int) -> Tuple[np.ndarray, np.ndarray, int]:
        index = self.indices[idx]
        with np.load(self.dir / "labels" / f"{index:07d}.npz", allow_pickle=False) as z:
            pitch = z["pitch"].astype(np.float32)
            trusted = z["trusted"].astype(bool)
            if "hop_size" in z.files:
                # Our curated 10 ms corpora explicitly mark both trusted voiced & trusted unvoiced
                hop = int(z["hop_size"])
            else:
                # Legacy 16 ms format (hop=256): trusted=False on pitch==0
                # simply means unvoiced; unvoiced frames are ALWAYS known/trusted!
                hop = self.default_hop
                trusted = trusted | (pitch == 0.0)
        return pitch, trusted, hop

    def audio_frames(self, idx: int) -> int:
        path = self.dir / "audio" / f"{self.indices[idx]:07d}.flac"
        return sf.info(str(path)).frames

    def read_audio(self, idx: int, start: int, frames: int) -> np.ndarray:
        path = self.dir / "audio" / f"{self.indices[idx]:07d}.flac"
        audio, _ = sf.read(str(path), dtype="float32", start=start, frames=frames)
        if audio.ndim > 1:
            audio = audio[:, 0]
        return audio


def split_corpora(corpora, seed: int):
    """Reserve independent calibration and validation clips, grouping identical PCM."""
    train, calibration, validation = [], [], []
    seen = set()
    for ds, weight in corpora:
        groups = {}
        for index in ds.indices:
            path = ds.dir / "audio" / f"{index:07d}.flac"
            with path.open("rb") as fh:
                # The mandatory first FLAC block is STREAMINFO. Its final 16 bytes
                # identify decoded samples independent of compression and metadata.
                header = fh.read(42)
                key = header[26:42]
                if header[:4] != b"fLaC" or len(key) != 16 or not any(key):
                    audio, _ = sf.read(path, dtype="int32")
                    key = hashlib.sha256(audio.tobytes()).digest()
            groups.setdefault(key, []).append(index)
        if seen.intersection(groups):
            raise ValueError(f"{ds.name}: repeated audio across corpora")
        seen.update(groups)
        keys = sorted(groups)
        random.Random(f"{seed}/{ds.name}").shuffle(keys)
        n = min(120, max(8, round(len(keys) * 0.02)), len(keys) // 3)
        if n == 0:
            raise ValueError(f"{ds.name}: need at least three distinct clips")
        for output, subset in ((calibration, keys[:n]), (validation, keys[n:2*n]),
                               (train, keys[2*n:])):
            part = copy.copy(ds)
            # Keep one representative per recording so duplicates cannot overweight it.
            part.indices = sorted(groups[key][0] for key in subset)
            output.append((part, weight))
    return train, calibration, validation


def any_voiced(voiced: np.ndarray) -> bool:
    return bool(np.any(voiced > 0.5))


class ChunkDataset(Dataset):
    """Multi-corpus chunk dataset with native 10 ms grid, RIR context, and exact pitch-shift."""

    def __init__(
        self,
        datasets: Sequence[AudioDataset],
        pools,
        rooms,
        seed: int,
        hop_size: int = DEFAULT_HOP_SIZE,
        chunk_seconds: float = 1.6,
        ctx_seconds: float = 2.0,
        margin_seconds: float = 0.4,
        fmin: float = C1_HZ,
        fmax: float = 2134.0,
        pitch_shift_prob: float = 0.45,
        pitch_shift_range: Tuple[float, float] = (0.72, 1.42),
        subharm_prob: float = 0.0,
        period3_share: float = 0.5,
        subharm_min_f0_k2: float = 0.0,
        subharm_min_f0_k3: float = 0.0,
        subharm_max_depth: float = 0.36,
        subharm_max_tone: float = 0.08,
        singing_musdb_prob: float = 0.0,
        gain_swell_prob: float = 0.0,
        gain_step_prob: float = 0.0,
    ):
        self.datasets = list(datasets)
        self.pools = pools
        self.rooms = rooms
        self.seed = int(seed)
        self.hop = int(hop_size)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.pitch_shift_prob = float(pitch_shift_prob)
        self.pitch_shift_range = (float(pitch_shift_range[0]), float(pitch_shift_range[1]))
        if not 0 <= subharm_prob <= 1:
            raise ValueError("subharm_prob must be in [0, 1]")
        if not 0 <= period3_share <= 1:
            raise ValueError("period3_share must be in [0, 1]")
        self.period3_share = float(period3_share)
        self.subharm_prob = float(subharm_prob)
        self.subharm_min_f0_k2 = float(subharm_min_f0_k2)
        self.subharm_min_f0_k3 = float(subharm_min_f0_k3)
        self.subharm_max_depth = float(subharm_max_depth)
        self.subharm_max_tone = float(subharm_max_tone)
        self.singing_musdb_prob = float(singing_musdb_prob)
        self.gain_swell_prob = float(gain_swell_prob)
        self.gain_step_prob = float(gain_step_prob)

        self.chunk_samples = int(round(chunk_seconds * SAMPLE_RATE / self.hop)) * self.hop
        self.ctx_samples = int(round(ctx_seconds * SAMPLE_RATE / self.hop)) * self.hop
        self.margin_samples = int(round(margin_seconds * SAMPLE_RATE / self.hop)) * self.hop
        self.expected_frames = self.chunk_samples // self.hop
        self.margin_frames = self.margin_samples // self.hop
        self.total_out_frames = self.expected_frames + 2 * self.margin_frames
        self.total_audio_samples = self.ctx_samples + self.chunk_samples + self.margin_samples

        self.offsets, acc = [], 0
        for ds in self.datasets:
            self.offsets.append(acc)
            acc += len(ds)
        self.total_files = acc

    def __len__(self) -> int:
        return self.total_files

    def __getitem__(self, key):
        idx, draw = int(key[0]), int(key[1])
        rng = random.Random(item_seed(self.seed, SALT_CHUNK, draw))
        ds_idx = bisect.bisect_right(self.offsets, idx) - 1
        sample_idx = idx - self.offsets[ds_idx]
        ds = self.datasets[ds_idx]

        src_pitch, src_trusted, src_hop = ds.load_labels(sample_idx)
        clip_duration_s = (len(src_pitch) * src_hop) / float(SAMPLE_RATE)

        # Optional exact resampling pitch-shift!
        # Playing original audio at speed `alpha` shifts all frequencies by exact `alpha`!
        alpha = 1.0
        if self.pitch_shift_prob > 0.0:
            prng = np.random.default_rng(item_seed(self.seed, SALT_PSHIFT, draw))
            if prng.random() < self.pitch_shift_prob:
                lo_s, hi_s = self.pitch_shift_range
                # Keep pitch comfortably inside [fmin, fmax] based on clip's voiced pitches
                vp = src_pitch[src_trusted & (src_pitch > 0)]
                if len(vp) > 0:
                    p5, p95 = float(np.percentile(vp, 5)), float(np.percentile(vp, 95))
                    lo_s = max(lo_s, (self.fmin * 1.05) / max(p5, 1.0))
                    hi_s = min(hi_s, (self.fmax * 0.96) / max(p95, 1.0))
                if hi_s > lo_s * 1.03:
                    alpha = float(np.exp(prng.uniform(math.log(lo_s), math.log(hi_s))))

        # Effective duration after speed-scaling by alpha is clip_duration_s / alpha
        eff_dur_s = clip_duration_s / alpha
        chunk_s = self.chunk_samples / float(SAMPLE_RATE)
        ctx_s = self.ctx_samples / float(SAMPLE_RATE)
        margin_s = self.margin_samples / float(SAMPLE_RATE)

        # Pick start time (in shifted timeline)
        max_start_s = max(0.0, eff_dur_s - chunk_s)
        start_s_shifted = 0.0 if max_start_s <= 0.0 else rng.uniform(0.0, max_start_s)

        # Window we need in shifted timeline: [start_s - ctx_s, start_s + chunk_s + margin_s]
        # Map to original audio sample range via t_orig = alpha * t_shifted
        win_start_orig_s = (start_s_shifted - ctx_s) * alpha
        win_end_orig_s = (start_s_shifted + chunk_s + margin_s) * alpha

        if abs(alpha - 1.0) < 1e-4:
            # Fast zero-resampling path!
            start_sample = int(round(start_s_shifted * SAMPLE_RATE))
            audio = np.zeros(self.total_audio_samples, dtype=np.float32)
            lo = max(0, start_sample - self.ctx_samples)
            left_pad = (start_sample - self.ctx_samples) - lo  # <= 0, so offset = -left_pad
            offset = self.ctx_samples - (start_sample - lo)
            want = self.total_audio_samples - offset
            got = ds.read_audio(sample_idx, lo, want)
            audio[offset : offset + len(got)] = got
            t_frame0_orig = (start_sample - self.margin_samples) / float(SAMPLE_RATE)
        else:
            # Read slightly padded region from original clip, then resample at exact ratio 1/alpha
            pad_orig = 256
            orig_lo = max(0, int(math.floor(win_start_orig_s * SAMPLE_RATE)) - pad_orig)
            orig_hi = max(orig_lo + 16, int(math.ceil(win_end_orig_s * SAMPLE_RATE)) + pad_orig)
            raw = ds.read_audio(sample_idx, orig_lo, orig_hi - orig_lo)
            # Resample from orig_sr = SAMPLE_RATE * alpha -> target_sr = SAMPLE_RATE
            # That compresses length by 1/alpha and multiplies every frequency by exact `alpha`!
            if len(raw) >= 16:
                shifted = soxr.resample(raw, SAMPLE_RATE * alpha, SAMPLE_RATE, quality="LQ").astype(np.float32)
            else:
                shifted = np.zeros(0, dtype=np.float32)

            # Place `shifted` accurately so that shifted sample index corresponds to win_start_orig_s / alpha
            orig_lo_shifted_idx = int(round((orig_lo / float(SAMPLE_RATE)) / alpha * SAMPLE_RATE))
            win_start_shifted_idx = int(round((start_s_shifted - ctx_s) * SAMPLE_RATE))
            audio = np.zeros(self.total_audio_samples, dtype=np.float32)
            dst_start = orig_lo_shifted_idx - win_start_shifted_idx
            src_start = max(0, -dst_start)
            dst_lo = max(0, dst_start)
            n_copy = min(len(shifted) - src_start, self.total_audio_samples - dst_lo)
            if n_copy > 0:
                audio[dst_lo : dst_lo + n_copy] = shifted[src_start : src_start + n_copy]
            # Exact timestamp in original audio for the first output frame (after ctx_samples - margin_samples)
            t_frame0_orig = (start_s_shifted - margin_s) * alpha

        # Frame centers for the full output window (margin + chunk + margin)
        # Note: after render() drops `ctx = ctx_samples - margin_samples`, frame 0 is centered at
        # `margin_samples` before chunk start -> total frames = expected_frames + 2 * margin_frames!
        dt_out_orig = (self.hop / float(SAMPLE_RATE)) * alpha
        frame_times_orig = t_frame0_orig + np.arange(self.total_out_frames, dtype=np.float64) * dt_out_orig

        pitch_full, voiced_full = resample_labels_continuous(
            src_pitch,
            src_trusted,
            src_hop,
            frame_times_orig,
            fmin=self.fmin,
            fmax=self.fmax,
            pitch_scale=alpha,
        )

        # Only supervise the interior chunk [margin_frames : margin_frames + expected_frames]
        # (margins provide clean receptive-field context so boundary artifacts never corrupt loss!)
        m = self.margin_frames
        pitch = np.full(self.total_out_frames, np.nan, dtype=np.float32)
        pitch[m : m + self.expected_frames] = pitch_full[m : m + self.expected_frames]

        out = {
            "audio": audio,
            "pitch": pitch,
            "pitch_full": np.nan_to_num(pitch_full, nan=0.0).astype(np.float32),
            "periodicity": voiced_full,
        }
        has_v = any_voiced(voiced_full)
        is_singing = ds.name in ("VocalSet", "GTSinger", "SynthSing")
        out.update(
            draw_augmentation(
                self.pools, self.rooms, self.seed, (draw,), len(audio), has_v,
                subharm_prob=self.subharm_prob, period3_share=self.period3_share,
                subharm_min_f0_k2=self.subharm_min_f0_k2,
                subharm_min_f0_k3=self.subharm_min_f0_k3,
                subharm_max_depth=self.subharm_max_depth,
                subharm_max_tone=self.subharm_max_tone,
                musdb_boost_prob=self.singing_musdb_prob if is_singing else 0.0,
                gain_swell_prob=self.gain_swell_prob,
                gain_step_prob=self.gain_step_prob,
            )
        )
        return out


class CorpusMixSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        lengths: Sequence[int],
        weights: Sequence[float],
        seed: int,
        epoch_samples: int | None = None,
    ):
        self.lengths = [int(n) for n in lengths]
        self.offsets, acc = [], 0
        for n in self.lengths:
            self.offsets.append(acc)
            acc += n
        self.seed = int(seed)
        self.epoch = 0
        total = int(epoch_samples) if epoch_samples is not None else acc
        s = float(sum(weights))
        # Largest remainder keeps the number of optimizer steps identical across mixes.
        exact = [w / s * total for w in weights]
        self.quota = [math.floor(q) for q in exact]
        order = sorted(range(len(exact)), key=lambda i: self.quota[i] - exact[i])
        for i in order[:total - sum(self.quota)]:
            self.quota[i] += 1

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(sum(self.quota))

    def _rng(self, *parts) -> random.Random:
        return random.Random(item_seed(self.seed, *parts))

    def _perm(self, d: int, p: int) -> List[int]:
        order = list(range(self.lengths[d]))
        self._rng(SALT_PERM, d, p).shuffle(order)
        return order

    def _epoch_indices(self, d: int) -> List[int]:
        n, q = self.lengths[d], self.quota[d]
        if n == 0 or q == 0:
            return []
        out = []
        start = self.epoch * q
        p, pos = start // n, start % n
        perm = self._perm(d, p)
        for _ in range(q):
            if pos == n:
                p += 1
                pos = 0
                perm = self._perm(d, p)
            out.append(self.offsets[d] + perm[pos])
            pos += 1
        return out

    def __iter__(self):
        idx = []
        for d in range(len(self.lengths)):
            idx.extend(self._epoch_indices(d))
        self._rng(SALT_SHUFFLE, self.epoch).shuffle(idx)
        base = self.epoch * len(self)
        return iter([(g, base + p) for p, g in enumerate(idx)])


def collate_fn(batch: List[dict]) -> dict:
    out = {}
    lmax = max(max(len(h) for h in s["rir"]) for s in batch)
    rir = np.zeros((len(batch), SOURCE_SLOTS + 1, lmax), dtype=np.float32)
    for b, s in enumerate(batch):
        for j, h in enumerate(s["rir"]):
            rir[b, j, : len(h)] = h
    out["rir"] = torch.from_numpy(rir)
    for k in batch[0]:
        if k == "rir":
            continue
        out[k] = torch.stack([torch.as_tensor(s[k]) for s in batch])
    return out


def load_corpora(root: str | Path, preset: str = "full") -> List[Tuple[AudioDataset, float]]:
    root = Path(root)
    spec = CORPORA_BASE if preset == "base" else CORPORA_FULL
    corpora = []
    for name, weight in spec:
        ds_dir = root / name
        if not (ds_dir / "audio").is_dir():
            raise FileNotFoundError(f"Missing training corpus directory: {ds_dir / 'audio'}")
        ds = AudioDataset(ds_dir)
        if not len(ds):
            raise FileNotFoundError(f"No FLAC files found under {ds_dir / 'audio'}")
        corpora.append((ds, float(weight)))
    return corpora


def build_loader(
    seed: int,
    workers: int,
    corpora: Sequence[Tuple[AudioDataset, float]],
    pools,
    rooms,
    batch_size: int = 24,
    hop_size: int = DEFAULT_HOP_SIZE,
    chunk_seconds: float = 1.6,
    ctx_seconds: float = 2.0,
    margin_seconds: float = 0.4,
    fmin: float = C1_HZ,
    fmax: float = 2134.0,
    pitch_shift_prob: float = 0.45,
    epoch_samples: int | None = 16000,
    subharm_prob: float = 0.0,
    period3_share: float = 0.5,
    subharm_min_f0_k2: float = 0.0,
    subharm_min_f0_k3: float = 0.0,
    subharm_max_depth: float = 0.36,
    subharm_max_tone: float = 0.08,
    singing_musdb_prob: float = 0.0,
    gain_swell_prob: float = 0.0,
    gain_step_prob: float = 0.0,
) -> Tuple[DataLoader, CorpusMixSampler]:
    datasets = [d for d, _w in corpora]
    weights = [w for _d, w in corpora]
    aug = ChunkDataset(
        datasets,
        pools,
        rooms,
        seed=seed,
        hop_size=hop_size,
        chunk_seconds=chunk_seconds,
        ctx_seconds=ctx_seconds,
        margin_seconds=margin_seconds,
        fmin=fmin,
        fmax=fmax,
        pitch_shift_prob=pitch_shift_prob,
        subharm_prob=subharm_prob,
        period3_share=period3_share,
        subharm_min_f0_k2=subharm_min_f0_k2,
        subharm_min_f0_k3=subharm_min_f0_k3,
        subharm_max_depth=subharm_max_depth,
        subharm_max_tone=subharm_max_tone,
        singing_musdb_prob=singing_musdb_prob,
        gain_swell_prob=gain_swell_prob,
        gain_step_prob=gain_step_prob,
    )
    sampler = CorpusMixSampler([len(d) for d in datasets], weights, seed=seed, epoch_samples=epoch_samples)
    kw = {"num_workers": workers}
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    loader = DataLoader(
        aug,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        **kw,
    )
    return loader, sampler


SPLIT_ROLES = ("train", "calibration", "validation")


def load_fixed_splits(
    dataset_root: str | Path,
    split_file: str | Path,
    preset: str = "full",
) -> Tuple[List[Tuple[AudioDataset, float]], List[Tuple[AudioDataset, float]], List[Tuple[AudioDataset, float]]]:
    """Load exact pre-audited train/calibration/validation clip IDs from a JSON split file."""
    spec = json.loads(Path(split_file).read_text())
    missing_roles = [r for r in SPLIT_ROLES if r not in spec]
    if missing_roles:
        raise ValueError(f"Split file {split_file} missing roles: {missing_roles}")

    parts = []
    seen_per_corpus: Dict[str, set[int]] = {}
    for role in SPLIT_ROLES:
        group = load_corpora(dataset_root, preset=preset)
        role_map = spec[role]
        for ds, _weight in group:
            if ds.name not in role_map:
                raise ValueError(f"Split file {split_file} missing corpus {ds.name!r} in role {role!r}")
            ids = [int(i) for i in role_map[ds.name]]
            if not ids:
                raise ValueError(f"Split file {split_file} has empty list for {role}/{ds.name}")
            valid = set(ds.indices)
            unknown = set(ids) - valid
            if unknown:
                raise ValueError(f"Split file {split_file} has unknown clip IDs for {ds.name}: {sorted(unknown)[:5]}")
            if len(ids) != len(set(ids)):
                raise ValueError(f"Split file {split_file} contains duplicate clip IDs in {role}/{ds.name}")
            prev = seen_per_corpus.setdefault(ds.name, set())
            overlap = prev.intersection(ids)
            if overlap:
                raise ValueError(
                    f"Split file {split_file} leaks clip IDs across splits in {ds.name}: {sorted(overlap)[:5]}"
                )
            prev.update(ids)
            ds.indices = ids
        parts.append(group)

    return parts[0], parts[1], parts[2]
