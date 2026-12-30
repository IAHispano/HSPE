"""Training pipeline for HSPE (Harmonic-Spectral Pitch Estimation) (AMP BF16/FP16, SWA, BN recalibration, Platt calibration).

Provides declarative presets for controlled ablations and full offline/realtime training:
  - tcn_offline   : Candidate A flagship (B=36, 100Hz, exact harmonic+valley stack, phase/IFD,
                    dilated TimeSym TCN + FiLM, rich confidence head, ~20k params)
  - tcn_b48       : Higher-res B=48 (25c/bin) variant
  - tcn_no_phase  : Ablation without phase coherence / IFD
  - tcn_bigru     : Ablation adding lightweight FrequencySubsampleBiGRU on top of TCN
  - tcn_bigru_sym : Offline BiGRU with time-reversal symmetric recurrent context
  - tcn_no_rich   : Ablation with minimal confidence head
  - tcn_wide      : Wider C=32 flagship (~32k params)
  - tcn_realtime  : Low-latency causal streaming variant (<= 30-40 ms total lookahead)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from . import augment
from .augment import POWER_FLOOR, SALT_BN_RECAL, SALT_CALIB, item_seed, load_pools
from .data import (
    any_voiced,
    build_loader,
    collate_fn,
    load_corpora,
    load_fixed_splits,
    split_corpora,
    resample_labels_continuous,
)
from .features import C1_HZ, DEFAULT_HOP_SIZE, SAMPLE_RATE
from .losses import cents_error, compute_hspe_loss, distill_loss, frame_masks, load_source
from .model import HSPEConfig, HSPENet, decode_pitch_hz

CALIB_GRID_POINTS = 401
CALIB_MIN_FRAMES = 10000
CALIB_RATE_BOUNDS = (0.05, 0.95)


def make_preset_config(preset: str) -> HSPEConfig:
    """Return a clean HSPEConfig for each architecture preset / ablation."""
    if preset == "tcn_offline":
        return HSPEConfig(
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            phase_windows=(960,),
            causal=False,
            use_bigru=False,
            use_rich_conf=True,
        )
    if preset == "tcn_wide":
        return HSPEConfig(
            bpo=36,
            channels=32,
            proj_channels=8,
            conf_channels=40,
            phase_windows=(480, 960),
            causal=False,
            use_bigru=False,
            use_rich_conf=True,
        )
    if preset == "tcn_b48":
        return HSPEConfig(
            bpo=48,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            phase_windows=(960,),
            causal=False,
            use_bigru=False,
            use_rich_conf=True,
        )
    if preset == "tcn_no_phase":
        return HSPEConfig(
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            phase_windows=(),
            phase_harmonics=(),
            causal=False,
            use_bigru=False,
            use_rich_conf=True,
        )
    if preset in ("tcn_bigru", "tcn_bigru_sym"):
        return HSPEConfig(
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            phase_windows=(960,),
            causal=False,
            use_bigru=True,
            symmetric_bigru=preset == "tcn_bigru_sym",
            bigru_hidden=96,
            use_rich_conf=True,
        )
    if preset == "v2_a0_minimal":
        # Ablation A0 (Minimal Baseline): 1 STFT (960) log-mag ONLY -> NO harmonic stack, NO phase,
        # NO FiLM, NO hand-engineered confidence cues -> 4 C=16 blocks -> SymSplitBiGRU (0.00 ms lag!)
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(),
            phase_harmonics=(),
            use_harmonic_stack=False,
            bpo=36,
            channels=16,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=False,
            use_bigru=True,
            sym_split_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_down_ch=8,
            gru_conf_dim=24,
            conf_gru_hidden=32,
            minimal_conf=True,
        )
    if preset == "v2_a1_harm":
        # Ablation A1: Exact A0 + harmonic-valley stacking (reduces F: 286 -> 219, faster & smaller!)
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(),
            phase_harmonics=(),
            use_harmonic_stack=True,
            bpo=36,
            channels=16,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=False,
            use_bigru=True,
            sym_split_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_down_ch=8,
            gru_conf_dim=24,
            conf_gru_hidden=32,
            minimal_conf=True,
        )
    if preset == "v2_a2_phase":
        # Ablation A2: Exact A1 + rotated phase coherence/IFD on w=960
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(960,),
            use_harmonic_stack=True,
            bpo=36,
            channels=16,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=False,
            use_bigru=True,
            sym_split_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_down_ch=8,
            gru_conf_dim=24,
            conf_gru_hidden=32,
            minimal_conf=True,
        )
    if preset == "hspe_v2_offline":
        # Definitive HSPE v2 Offline flagship (~53-58x RT, ~8.9 MB ONNX, <1 ms chirp lag with clean_sym):
        # Strictly proven components from A0->A2 + v2_pro ablations:
        # 3-STFT (480, 960, 1920) + dual-window rotated phase/IFD (960, 1920) + exact harmonic-valley stack ->
        # 5 full-res C=24 blocks (NO FiLM) -> 2-layer 160-BiGRU (12ch down, 4x PixelShuffle, ZERO Resize) ->
        # post-BiGRU octave verification + local refinement ->
        # minimal 100% gain-invariant BiGRU-conditioned 48-BiGRU confidence head (ZERO hand-crafted cues).
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960, 1920),
            phase_windows=(960, 1920),
            use_harmonic_stack=True,
            bpo=36,
            channels=24,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, False),
                (5, -1, 5, 8, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=160,
            gru_layers=2,
            gru_down_ch=12,
            post_octave_block=True,
            gru_conf_dim=32,
            conf_gru_hidden=48,
            minimal_conf=True,
        )
    if preset == "hspe_v2_fast":
        # Definitive HSPE-Fast v2 streaming flagship (~275x RT, <1 MB ONNX, 40 ms lookahead, 0 streaming diffs):
        # Single 60 ms STFT + rotated phase/IFD + harmonic-valley stack -> 4 causal C=16 blocks (NO FiLM) ->
        # 1-layer causal 64-GRU (4x PixelShuffle, ZERO Resize) -> 1 causal post block ->
        # minimal 100% gain-invariant causal confidence head (1.28 s causal peak contrast + GRU state).
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(960,),
            harmonics=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0),
            phase_harmonics=(0.5, 1.0, 2.0, 3.0),
            bpo=24,
            channels=16,
            proj_channels=8,
            conf_channels=24,
            blocks=(
                (7, 1, 5, 1, 1, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=True,
            use_bigru=True,
            bigru_hidden=64,
            gru_layers=1,
            gru_down_ch=8,
            post_octave_block=False,
            gru_conf_dim=16,
            conf_gru_hidden=0,
            minimal_conf=True,
        )
    if preset == "v2_clean_flagship":
        # Final clean HSPE v2 Offline (~65x RT, ~6.5 MB, 1.12M params):
        # Strictly ablated components only: 3-STFT (480, 960, 1920) + 1 rotated phase (960) +
        # harmonic-valley stack -> 5 full-res C=24 blocks (NO FiLM) -> 2-layer 128-BiGRU
        # (4x PixelShuffle, ZERO Resize) -> 1 post block -> minimal gain-invariant 48-BiGRU conf head.
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960, 1920),
            phase_windows=(960,),
            use_harmonic_stack=True,
            bpo=36,
            channels=24,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, False),
                (5, -1, 5, 8, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_down_ch=8,
            post_octave_block=False,
            gru_conf_dim=24,
            conf_gru_hidden=48,
            minimal_conf=True,
        )
    if preset == "v2_1_offline":
        # Drift-proof HSPE v2.1 Offline (~62x RT, 6.58 MB, 1.12M params):
        # Identical backbone to v2_clean_flagship, replacing global clip RMS with
        # strictly local even-symmetric pools (2.01 s / 0.51 s) and bounded GRU horizon.
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960, 1920),
            phase_windows=(960,),
            use_harmonic_stack=True,
            bpo=36,
            channels=24,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, False),
                (5, -1, 5, 8, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_down_ch=8,
            post_octave_block=False,
            gru_conf_dim=24,
            conf_gru_hidden=48,
            local_offline_rms=True,
            bounded_horizon=True,
            minimal_conf=True,
        )
    if preset == "v2_1_fast":
        # Drift-proof HSPE-Fast v2.1 (~277x RT, 0.96 MB, 40 ms lookahead, exact stateful streaming):
        # Identical backbone to hspe_v2_fast trained with bounded GRU horizon + TBPTT carry.
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(960,),
            harmonics=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0),
            phase_harmonics=(0.5, 1.0, 2.0, 3.0),
            bpo=24,
            channels=16,
            proj_channels=8,
            conf_channels=24,
            blocks=(
                (7, 1, 5, 1, 1, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=True,
            use_bigru=True,
            bigru_hidden=64,
            gru_layers=1,
            gru_down_ch=8,
            post_octave_block=False,
            gru_conf_dim=16,
            conf_gru_hidden=0,
            bounded_horizon=True,
            minimal_conf=True,
        )
    if preset == "v2_a3_multires":
        # Clean, fast, 0.00 ms-lag Flagship Offline: (480, 960, 1920) + 1 phase (960) + C=24 +
        # SymSplitBiGRU(144, 2L, down=10) + minimal gain-invariant 48-BiGRU confidence head
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960, 1920),
            phase_windows=(960,),
            use_harmonic_stack=True,
            bpo=36,
            channels=24,
            proj_channels=8,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, False),
                (5, -1, 5, 8, 0, False),
            ),
            causal=False,
            use_bigru=True,
            sym_split_bigru=True,
            bigru_hidden=144,
            gru_layers=2,
            gru_down_ch=10,
            post_octave_block=False,
            gru_conf_dim=24,
            conf_gru_hidden=48,
            minimal_conf=True,
        )
    if preset == "tcn_v2_pro":
        # Full-strength HSPE v2 Offline flagship (~55-62x RT on 1 CPU core, ~8.5 MB ONNX):
        # 3-STFT (30/60/120 ms) + dual-window rotated phase/IFD (60 & 120 ms) + B=36 harmonic stack ->
        # 5 full-res C=24 blocks (no FiLM) -> 2-layer 160-BiGRU (12ch down, 4x pixel-shuffle up) ->
        # post-BiGRU octave verification + local refinement ->
        # 100% gain-invariant + local/global rel-RMS + BiGRU-conditioned 48-BiGRU confidence head.
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960, 1920),
            phase_windows=(960, 1920),
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=40,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, False),
                (5, -1, 5, 8, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=160,
            gru_layers=2,
            gru_down_ch=12,
            post_octave_block=True,
            gru_conf_dim=32,
            conf_gru_hidden=48,
            gain_invariant_conf=True,
            use_local_rms=True,
            use_rich_conf=True,
        )
    if preset == "tcn_v2_pro_noharm":
        # Controlled ablation of tcn_v2_pro without harmonic-valley stacking (pure log-spec + phase)
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960, 1920),
            phase_windows=(960, 1920),
            bpo=36,
            use_harmonic_stack=False,
            channels=24,
            proj_channels=8,
            conf_channels=40,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, False),
                (5, -1, 5, 8, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=160,
            gru_layers=2,
            gru_down_ch=12,
            post_octave_block=True,
            gru_conf_dim=32,
            conf_gru_hidden=48,
            gain_invariant_conf=True,
            use_local_rms=True,
            use_rich_conf=True,
        )
    if preset == "tcn_fast_v2":
        # HSPE-Fast v2 (~260+x RT, ~1.0 MB, 40 ms lookahead, exact 1-tensor stateful streaming):
        # Single 60 ms STFT + phase/IFD -> 4 causal C=16 blocks (no FiLM) -> causal 1-layer 64-GRU
        # (4x pixel-shuffle up, zero Resize) -> post causal block -> causal 100% gain-invariant
        # GRU-conditioned confidence head.
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(960,),
            harmonics=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0),
            phase_harmonics=(0.5, 1.0, 2.0, 3.0),
            bpo=24,
            channels=16,
            proj_channels=8,
            conf_channels=24,
            blocks=(
                (7, 1, 5, 1, 1, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=True,
            use_bigru=True,
            bigru_hidden=64,
            gru_layers=1,
            gru_down_ch=8,
            post_octave_block=False,
            gru_conf_dim=16,
            conf_gru_hidden=0,
            gain_invariant_conf=True,
            use_rich_conf=True,
        )
    if preset == "tcn_clean_v2":
        # Ultra-clean HSPE v2 Offline (~115x RT on 1 CPU core, 4.44 MB ONNX, 1.00M params):
        # Single 60 ms complex STFT + B=36 harmonic stack -> 4 full-res C=16 blocks (no FiLM) ->
        # 2-layer 128-BiGRU (4x pixel-shuffle up, zero Resize) -> 1 post block ->
        # 100% gain-invariant BiGRU-conditioned 1-layer 48-BiGRU confidence head.
        return HSPEConfig(
            arch="clean_v2",
            windows=(960,),
            phase_windows=(960,),
            bpo=36,
            channels=16,
            proj_channels=8,
            conf_channels=40,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_conf_dim=24,
            conf_gru_hidden=48,
            gain_invariant_conf=True,
            use_rich_conf=True,
        )
    if preset == "tcn_clean_v2_2stft":
        # Same ultra-clean v2 with dual (30 ms + 60 ms) STFT (~105x RT, 4.73 MB ONNX)
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960),
            phase_windows=(960,),
            bpo=36,
            channels=16,
            proj_channels=8,
            conf_channels=40,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_conf_dim=24,
            conf_gru_hidden=48,
            gain_invariant_conf=True,
            use_rich_conf=True,
        )
    if preset == "tcn_clean_v2_wide":
        # Higher-capacity C=24 dual-STFT (480, 960) clean v2 (~79x RT, 5.18 MB ONNX, 1.12M params)
        return HSPEConfig(
            arch="clean_v2",
            windows=(480, 960),
            phase_windows=(960,),
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=40,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (5, -1, 5, 4, 0, False),
            ),
            causal=False,
            use_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_conf_dim=24,
            conf_gru_hidden=48,
            gain_invariant_conf=True,
            use_rich_conf=True,
        )
    if preset == "tcn_pyramid_v2":
        # HSPE v2 Offline: 3-stage Frequency-Pyramid U-Net (16/24/32 ch, pixel-shuffle up) +
        # 2-layer 128-BiGRU + BiGRU-conditioned utterance-relative confidence head.
        # ~845k params, ~4.9 MB ONNX, ~86x RT on 1 CPU core (~33% faster than v1 offline!).
        return HSPEConfig(
            arch="pyramid",
            windows=(960, 1920),
            phase_windows=(960,),
            bpo=36,
            channels=16,
            pyramid_channels=(16, 24, 32),
            proj_channels=8,
            conf_channels=40,
            causal=False,
            use_bigru=True,
            bigru_hidden=128,
            gru_layers=2,
            gru_conf_dim=24,
            use_rel_rms=True,
            use_rich_conf=True,
        )
    if preset == "tcn_no_rich":
        return HSPEConfig(
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            phase_windows=(960,),
            causal=False,
            use_bigru=False,
            use_rich_conf=False,
        )
    if preset == "tcn_realtime":
        # Low-latency strictly causal streaming variant:
        # Windows=(480, 960) -> max half-window lookahead = 480 samples = 30.0 ms.
        # Strictly causal neural future taps = 0 -> total lookahead = 30.0 ms.
        return HSPEConfig(
            windows=(480, 960),
            phase_windows=(960,),
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            blocks=(
                (7, 1, 5, 1, 0, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, False),
                (7, 2, 5, 4, 0, True),
                (5, -1, 5, 8, 0, False),
                (7, 1, 5, 2, 0, False),
            ),
            causal=True,
            use_bigru=False,
            use_rich_conf=True,
        )
    if preset in ("tcn_fast", "tcn_realtime_v2"):
        # Ultra-fast causal streaming flagship (270.6x RT 1-core CPU, 0.97 MB ONNX):
        # Single 60 ms hop-aligned STFT + rotated phase/IFD (30 ms STFT lookahead),
        # B=24 log-freq grid (147 pitch bins), C=16 AVX2 NCHWc-fused causal TCN (4 blocks,
        # +10 ms future tap on blk 0 -> 40 ms total lookahead), + causal 64-hidden GRU
        # (0 ms lookahead, infinite causal room-reverb decay memory).
        return HSPEConfig(
            windows=(960,),
            phase_windows=(960,),
            harmonics=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0),
            phase_harmonics=(0.5, 1.0, 2.0, 3.0),
            bpo=24,
            channels=16,
            proj_channels=8,
            conf_channels=24,
            blocks=(
                (7, 1, 5, 1, 1, False),
                (5, -1, 3, 1, 0, False),
                (7, 1, 5, 2, 0, True),
                (5, -1, 5, 4, 0, False),
            ),
            causal=True,
            use_bigru=True,
            bigru_hidden=64,
            use_rich_conf=True,
        )
    raise ValueError(f"Unknown preset: {preset!r}")


class WarmupCosineScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        steps_per_epoch: int,
        min_lr_factor: float = 1e-4,
        decay_frac: float = 0.35,
    ):
        self.warmup_steps = max(1, warmup_epochs * steps_per_epoch)
        self.t_total = max(self.warmup_steps + 1, total_epochs * steps_per_epoch)
        self.min_lr_factor = float(min_lr_factor)
        self.decay_frac = float(decay_frac)
        super().__init__(optimizer, self._lr_lambda)

    def _lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            p = float(step) / float(self.warmup_steps)
            return self.min_lr_factor + (1.0 - self.min_lr_factor) * p
        span = float(max(1, self.t_total - self.warmup_steps))
        hold = span * (1.0 - self.decay_frac)
        t = float(step - self.warmup_steps)
        if t < hold:
            return 1.0
        p = min(1.0, max(0.0, (t - hold) / max(1.0, span - hold)))
        return max(self.min_lr_factor, 0.5 * (1.0 + math.cos(math.pi * p)))


def _reverse_centered(audio: torch.Tensor, hop_size: int, n_frames: int) -> torch.Tensor:
    """Time-reverse audio preserving exact frame-center alignment (k*hop <-> (T-1-k)*hop)."""
    core = (n_frames - 1) * hop_size + 1
    rev = audio[..., :core].flip(-1)
    tail = audio.shape[-1] - core
    if tail > 0:
        rev = torch.nn.functional.pad(rev, (0, tail))
    return rev


def _swap_bidir_h0(h0: torch.Tensor | None) -> torch.Tensor | None:
    """Swap forward/backward initial hidden states for bidirectional time-reversal passes."""
    if h0 is None:
        return None
    n_states, bsz, hidden = h0.shape
    return h0.view(n_states // 2, 2, bsz, hidden).flip(1).reshape(n_states, bsz, hidden).contiguous()


def augment_batch(
    batch: dict,
    ctx: int,
    hop_size: int,
    device: torch.device,
    *,
    paired: bool = False,
    clean_rev_prob: float = 0.0,
) -> dict:
    moved = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    audio = augment.render(moved, ctx, hop_size=hop_size)
    pitch = moved["pitch"]
    clean = moved["audio"][:, ctx:] if paired else None
    st = moved["stage_on"]
    sym_ok = (~st[:, 1].bool()) & (~st[:, 2].bool())
    if clean_rev_prob > 0.0:
        # Only flip examples without room RIR or causal min-phase mic filtering so
        # asymmetric reverb/filter modeling is preserved while clean chirp lag -> 0 ms.
        flip = sym_ok & (torch.rand(audio.shape[0], device=device) < clean_rev_prob)
        if flip.any():
            rows = torch.nonzero(flip, as_tuple=False).squeeze(-1)
            nf = pitch.shape[1]
            audio = audio.clone()
            audio[rows] = _reverse_centered(audio[rows], hop_size, nf)
            pitch = pitch.clone()
            pitch[rows] = pitch[rows].flip(-1)
            if clean is not None:
                clean = clean.clone()
                clean[rows] = _reverse_centered(clean[rows], hop_size, nf)
    result = {"audio": audio, "pitch": pitch, "sym_ok": sym_ok}
    if paired:
        result["clean"] = clean
    return result


def rendered_batches(
    loader,
    ctx: int,
    hop_size: int,
    device: torch.device,
    *,
    paired: bool = False,
    clean_rev_prob: float = 0.0,
):
    batches = iter(loader)  # start worker processes on the main thread
    queue: Queue = Queue(maxsize=2)

    def work():
        try:
            for batch in batches:
                queue.put(
                    augment_batch(
                        batch,
                        ctx,
                        hop_size,
                        device,
                        paired=paired,
                        clean_rev_prob=clean_rev_prob,
                    )
                )
            queue.put(None)
        except BaseException as e:
            queue.put(e)

    Thread(target=work, daemon=True).start()
    while (item := queue.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        yield item


def swa_average(paths: List[Path]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    n = 0
    for path in paths:
        sd = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        for k, v in sd.items():
            if "num_batches_tracked" in k:
                out[k] = v.clone()
            elif k in out:
                out[k] += v.float()
            else:
                out[k] = v.float().clone()
        n += 1
    for k in out:
        if "num_batches_tracked" not in k:
            out[k] /= float(max(1, n))
    return out


def recalibrate_bn(
    cfg: HSPEConfig,
    state_dict: dict,
    corpora,
    pools,
    rooms,
    workers: int,
    ctx: int,
    device: torch.device,
    seed: int,
    n_batches: int = 100,
    batch_size: int = 24,
    chunk_seconds: float = 1.6,
    ctx_seconds: float = 2.0,
    margin_seconds: float = 0.4,
) -> dict:
    net = HSPENet(cfg).to(device)
    net.load_state_dict(state_dict)
    for m in net.modules():
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    loader, sampler = build_loader(
        item_seed(seed, SALT_BN_RECAL),
        workers,
        corpora,
        pools,
        rooms,
        batch_size=batch_size,
        hop_size=cfg.hop_size,
        chunk_seconds=chunk_seconds,
        ctx_seconds=ctx_seconds,
        margin_seconds=margin_seconds,
        fmin=cfg.fmin,
        fmax=cfg.fmax_pitch,
        epoch_samples=n_batches * batch_size + batch_size,
    )
    sampler.set_epoch(1)
    n = 0
    with torch.no_grad():
        for b in loader:
            net(augment_batch(b, ctx, cfg.hop_size, device)["audio"].float())
            n += 1
            if n >= n_batches:
                break
    net.eval()
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def fit_platt(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    X = np.stack([z, np.ones_like(z)], axis=1)

    def bce(w):
        u = X @ w
        return float(np.mean(np.logaddexp(0.0, u) - y * u))

    def grad(w):
        return X.T @ (expit(X @ w) - y) / len(y)

    res = minimize(bce, np.array([1.0, 0.0]), jac=grad, method="BFGS")
    if not res.success:
        raise RuntimeError(f"Platt calibration did not converge: {res.message}")
    return float(res.x[0]), float(res.x[1])


def score_clips(
    cfg: HSPEConfig,
    soup: dict,
    corpora,
    pools,
    rooms,
    device: torch.device,
    seed: int,
    clips_per_corpus: int = 120,
    max_seconds: float = 10.0,
    tol_cents: float = 50.0,
):
    """Collect predictions on fixed augmented clips without updating model statistics."""
    prev_fft_cache = None
    if device.type == "cuda":
        prev_fft_cache = torch.backends.cuda.cufft_plan_cache.max_size
        torch.backends.cuda.cufft_plan_cache.clear()
        torch.backends.cuda.cufft_plan_cache.max_size = 16
        torch.cuda.empty_cache()
    try:
        return _score_clips_inner(cfg, soup, corpora, pools, rooms, device, seed, clips_per_corpus, max_seconds, tol_cents)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.cufft_plan_cache.clear()
            if prev_fft_cache is not None:
                torch.backends.cuda.cufft_plan_cache.max_size = prev_fft_cache
            torch.cuda.empty_cache()


def _score_clips_inner(
    cfg: HSPEConfig,
    soup: dict,
    corpora,
    pools,
    rooms,
    device: torch.device,
    seed: int,
    clips_per_corpus: int = 120,
    max_seconds: float = 10.0,
    tol_cents: float = 50.0,
):
    net = HSPENet(cfg).to(device)
    net.load_state_dict(soup)
    net.eval()

    log_centers = net.log_pitch_centers
    max_frames = int(max_seconds * SAMPLE_RATE / cfg.hop_size)
    calib_seed = item_seed(seed, SALT_CALIB)
    rng = np.random.default_rng(calib_seed)

    zs, ys, vs = [], [], []
    for d, (ds, _w) in enumerate(corpora):
        idxs = rng.choice(len(ds), size=min(clips_per_corpus, len(ds)), replace=False)
        for i in idxs:
            src_pitch, src_trusted, src_hop = ds.load_labels(int(i))
            dur_s = min(max_seconds, (len(src_pitch) * src_hop) / float(SAMPLE_RATE))
            nf = min(max_frames, int(dur_s * SAMPLE_RATE / cfg.hop_size))
            if nf < 10:
                continue
            audio = ds.read_audio(int(i), 0, nf * cfg.hop_size)
            if len(audio) < nf * cfg.hop_size or float(np.mean(audio ** 2)) < POWER_FLOOR:
                continue
            times = np.arange(nf, dtype=np.float64) * (cfg.hop_size / float(SAMPLE_RATE))
            truth, voiced = resample_labels_continuous(
                src_pitch, src_trusted, src_hop, times, fmin=cfg.fmin, fmax=cfg.fmax_pitch
            )
            sample = {"audio": audio, "pitch": truth, "periodicity": voiced}
            sample.update(
                augment.draw_augmentation(pools, rooms, calib_seed, (d, int(i)), len(audio), any_voiced(voiced))
            )
            batch = collate_fn([sample])
            batch = {k: v.to(device) for k, v in batch.items()}
            x = augment.render(batch, 0, hop_size=cfg.hop_size)
            with torch.inference_mode():
                plogits, clogit, _vlogit = net(x)
                z = clogit[0].cpu()
                f0, _ = decode_pitch_hz(plogits[0], log_centers, decode_window=cfg.decode_window)
                f0 = f0.cpu()
            t_t = torch.from_numpy(truth)
            m = min(len(z), len(t_t))
            z, f0, t_t = z[:m], f0[:m], t_t[:m]
            keep, is_voiced = frame_masks(t_t)
            y = is_voiced & (cents_error(f0, t_t) <= tol_cents)
            zs.append(z[keep].double())
            ys.append(y[keep].double())
            vs.append(is_voiced[keep].double())

    z_all = torch.cat(zs).numpy()
    y_all = torch.cat(ys).numpy()
    v_all = torch.cat(vs).numpy()
    return z_all, y_all, v_all


def validation_metrics(z, y, voiced):
    """Pitch and voicing F1 at a fixed 0.5 confidence threshold."""
    if not len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid validation logits")
    predicted = z >= 0
    denom = max(1, predicted.sum() + voiced.sum())
    return {
        "frames": len(z),
        "pitch_f1_50c": float(2 * y[predicted].sum() / denom),
        "voicing_f1": float(2 * voiced[predicted].sum() / denom),
    }


def calibrate_confidence(cfg, soup, corpora, pools, rooms, device, seed):
    z_all, y_all, v_all = score_clips(cfg, soup, corpora, pools, rooms, device, seed)
    rate = float((y_all > 0).mean())
    if len(z_all) < CALIB_MIN_FRAMES or not (CALIB_RATE_BOUNDS[0] < rate < CALIB_RATE_BOUNDS[1]):
        raise RuntimeError(f"Calibration stream degenerate: {len(z_all)} frames, rate={rate:.3f}")

    a, b = fit_platt(z_all, y_all)
    if a <= 0:
        raise RuntimeError(f"Platt calibration inverted (a={a:.4f})")

    cal = expit(a * z_all + b)
    ths = np.linspace(0.0, 1.0, CALIB_GRID_POINTS)
    order, pos = np.sort(cal), np.sort(cal[y_all > 0])
    n_pred = len(order) - np.searchsorted(order, ths, side="left")
    hits = len(pos) - np.searchsorted(pos, ths, side="left")
    f1s = 2.0 * hits / np.maximum(n_pred + (v_all > 0).sum(), 1)
    star = int(np.argmax(f1s))
    theta = float(np.clip(ths[star], 0.02, 0.98))
    shift = math.log(theta / (1.0 - theta))

    soup = {k: v.clone() for k, v in soup.items()}
    soup["correctness_out.weight"] = soup["correctness_out.weight"] * a
    soup["correctness_out.bias"] = soup["correctness_out.bias"] * a + (b - shift)

    calib_info = {
        "frames": int(len(z_all)),
        "platt_a": round(a, 5),
        "platt_b": round(b, 5),
        "optimal_theta_before_shift": round(theta, 4),
        "calib_pitch_f1": round(float(f1s[star]), 4),
    }
    return soup, calib_info


def main():
    parser = argparse.ArgumentParser(description="Train HSPE (Harmonic-Spectral Pitch Estimation)")
    parser.add_argument("--dataset", type=Path, default=Path("dataset/train"))
    parser.add_argument("--corpora", choices=("base", "full"), default="full")
    parser.add_argument("--validation-corpora", choices=("base", "full"), default=None)
    parser.add_argument("--validate-every", type=int, default=0,
                        help="Save and score uncalibrated weights every N epochs (0 disables)")
    parser.add_argument("--preset", default="tcn_offline")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--epoch-samples", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--swa-tail", type=float, default=0.2)
    parser.add_argument("--decay-frac", type=float, default=0.35)
    parser.add_argument("--chunk-seconds", type=float, default=1.6)
    parser.add_argument("--ctx-seconds", type=float, default=2.0)
    parser.add_argument("--margin-seconds", type=float, default=None)
    parser.add_argument("--pitch-shift-prob", type=float, default=0.45)
    parser.add_argument("--subharm-prob", type=float, default=0.0,
                        help="Probability of phase-locked period-2/3 vocal subharmonic roughness augmentation")
    parser.add_argument("--period3-share", type=float, default=0.5,
                        help="Fraction of rough examples with period tripling instead of doubling")
    parser.add_argument("--subharm-min-f0-k2", type=float, default=0.0)
    parser.add_argument("--subharm-min-f0-k3", type=float, default=0.0)
    parser.add_argument("--subharm-max-depth", type=float, default=0.36)
    parser.add_argument("--subharm-max-tone", type=float, default=0.08)
    parser.add_argument("--singing-musdb-prob", type=float, default=0.0)
    parser.add_argument("--gain-swell-prob", type=float, default=0.0)
    parser.add_argument("--gain-step-prob", type=float, default=0.0,
                        help="Probability of +/-6..18 dB interior loudness step preserving SNR")
    parser.add_argument("--gru-z-cap", type=float, default=0.0,
                        help="Upper bound on GRU update gate z_t (e.g. 0.95 -> 99%% decay in 0.9s; 0 disables)")
    parser.add_argument("--gru-z-weight", type=float, default=0.0,
                        help="Penalty weight for GRU update-gate logits exceeding logit(gru-z-cap)")
    parser.add_argument("--tbptt-carry-prob", type=float, default=0.0,
                        help="Per-sample probability of carrying detached GRU states across consecutive batches")
    parser.add_argument("--fine-cents-weight", type=float, default=0.35)
    parser.add_argument("--velocity-weight", type=float, default=0.15)
    parser.add_argument("--voicing-weight", type=float, default=0.25)
    parser.add_argument("--soft-f1-weight", type=float, default=0.0)
    parser.add_argument("--clean-rev-prob", type=float, default=0.0,
                        help="Probability of exact center-preserving time reversal on non-room/non-mic chunks")
    parser.add_argument("--clean-sym-weight", type=float, default=0.0,
                        help="Weight of time-reversal pitch symmetry KL loss on non-room/non-mic chunks (0 inference cost)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    parser.add_argument("--keep-epoch-ckpts", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    parser.add_argument("--pause-after", type=int, help="Stop at this completed epoch without changing the LR schedule")
    parser.add_argument("--dry-run", action="store_true", help="Run two optimizer steps without saving weights")
    distill_grp = parser.add_argument_group("Warm-start & clean-teacher distillation")
    distill_grp.add_argument("--init-weights", type=Path, help="Warm-start from an uncalibrated raw checkpoint")
    distill_grp.add_argument("--clean-teacher", type=Path, help="Frozen HSPE weights for paired clean-view distillation")
    distill_grp.add_argument("--teacher-weight", type=float, help="Distillation weight (default 0.2 with a teacher)")
    distill_grp.add_argument("--draw-seed", type=int, help="Change training examples and degradations while keeping splits fixed")
    parser.add_argument("--split-file", type=Path, default=None, help="Load pre-audited fixed train/calibration/validation split JSON")
    parser.add_argument("--eval-seed", type=int, default=None, help="Fixed seed for calibration/validation rendering (validation uses eval_seed + 1)")
    parser.add_argument("--cold-start-prob", type=float, default=0.0, help="Probability of slicing off left margin so causal models train on true t=0 utterance starts")
    args = parser.parse_args()
    pause_after = vars(args).pop("pause_after")
    if pause_after is not None and (args.dry_run or not 1 <= pause_after < args.epochs):
        parser.error("--pause-after requires a non-dry run and an epoch before the final epoch")
    if args.teacher_weight is not None and args.clean_teacher is None:
        parser.error("--teacher-weight requires --clean-teacher")
    if args.clean_teacher is not None and args.teacher_weight is None:
        args.teacher_weight = 0.2
    if args.teacher_weight is not None and not 0 < args.teacher_weight < math.inf:
        parser.error("--teacher-weight must be finite and positive")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_preset_config(args.preset)

    if args.margin_seconds is None:
        if cfg.causal:
            args.margin_seconds = 0.64 if cfg.use_bigru else 1.12
        else:
            args.margin_seconds = 0.60
    if not 0 <= args.margin_seconds <= args.ctx_seconds:
        parser.error("margin must be between zero and ctx-seconds")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = HSPENet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf_l, rf_r = model.receptive_field_frames()
    print(
        f"[HSPE] preset={args.preset} params={n_params:,} bpo={cfg.bpo} "
        f"n_pitch={model.n_pitch} hop={cfg.hop_size} causal={cfg.causal} "
        f"conv_rf=(-{rf_l*10}ms, +{rf_r*10}ms) recurrent={cfg.use_bigru}",
        flush=True,
    )

    if args.split_file is not None:
        if args.validation_corpora and args.validation_corpora != args.corpora:
            parser.error("--split-file cannot be combined with a different --validation-corpora")
        corpora, calibration, validation = load_fixed_splits(
            args.dataset, args.split_file, preset=args.corpora
        )
    else:
        corpora, calibration, validation = split_corpora(
            load_corpora(args.dataset, preset=args.corpora), args.seed
        )
        if args.validation_corpora and args.validation_corpora != args.corpora:
            _, _, validation = split_corpora(load_corpora(args.dataset, preset=args.validation_corpora), args.seed)
    print(f"[HSPE] device={device} split sizes (train/calibration/validation)="
          f"{[sum(len(ds) for ds, _ in part) for part in (corpora, calibration, validation)]}", flush=True)
    pools, rooms = load_pools(str(args.dataset / "augmentation"))
    print(
        "[HSPE] corpora="
        + ", ".join(f"{ds.name}({len(ds)}:{w:.2f})" for ds, w in corpora),
        flush=True,
    )

    loader, sampler = build_loader(
        seed=args.seed if args.draw_seed is None else args.draw_seed,
        workers=args.workers,
        corpora=corpora,
        pools=pools,
        rooms=rooms,
        batch_size=args.batch_size,
        hop_size=cfg.hop_size,
        chunk_seconds=args.chunk_seconds,
        ctx_seconds=args.ctx_seconds,
        margin_seconds=args.margin_seconds,
        fmin=cfg.fmin,
        fmax=cfg.fmax_pitch,
        pitch_shift_prob=args.pitch_shift_prob,
        subharm_prob=args.subharm_prob,
        period3_share=args.period3_share,
        subharm_min_f0_k2=args.subharm_min_f0_k2,
        subharm_min_f0_k3=args.subharm_min_f0_k3,
        subharm_max_depth=args.subharm_max_depth,
        subharm_max_tone=args.subharm_max_tone,
        singing_musdb_prob=args.singing_musdb_prob,
        gain_swell_prob=args.gain_swell_prob,
        gain_step_prob=args.gain_step_prob,
        epoch_samples=args.batch_size * 2 if args.dry_run else args.epoch_samples,
    )

    ctx_drop = int(round((args.ctx_seconds - args.margin_seconds) * SAMPLE_RATE / cfg.hop_size)) * cfg.hop_size

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = WarmupCosineScheduler(
        opt,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        steps_per_epoch=len(loader),
        min_lr_factor=1e-4,
        decay_frac=args.decay_frac,
    )

    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    args.out.mkdir(parents=True, exist_ok=True)
    epochs_dir = args.out / "epochs"
    epochs_dir.mkdir(exist_ok=True)
    checkpoint = args.out / "latest.pt"
    config_path = args.out / "config.json"
    first_epoch = 1
    splits = {name: {ds.name: ds.indices for ds, _ in part}
              for name, part in zip(("train", "calibration", "validation"), (corpora, calibration, validation))}
    teacher = None
    experiment = bool(args.init_weights or args.clean_teacher)
    if experiment:
        if args.init_weights:
            initial, args.init_sha256 = load_source(args.init_weights, splits, cfg, teacher=False)
            model.load_state_dict(initial.state_dict())
            del initial
        if args.clean_teacher:
            teacher, args.teacher_sha256 = load_source(args.clean_teacher, splits, cfg, teacher=True)
            teacher.to(device)
    # Preserve the configuration schema of existing runs, including --resume.
    omit = {"draw_seed"} if args.draw_seed is None else set()
    if args.split_file is None:
        omit.add("split_file")
    if args.eval_seed is None:
        omit.add("eval_seed")
    if not args.cold_start_prob:
        omit.add("cold_start_prob")
    if args.period3_share == 0.5:
        omit.add("period3_share")
    if not args.subharm_prob:
        omit.add("subharm_prob")
    if not args.subharm_min_f0_k2:
        omit.add("subharm_min_f0_k2")
    if not args.subharm_min_f0_k3:
        omit.add("subharm_min_f0_k3")
    if args.subharm_max_depth == 0.36:
        omit.add("subharm_max_depth")
    if args.subharm_max_tone == 0.08:
        omit.add("subharm_max_tone")
    if not args.singing_musdb_prob:
        omit.add("singing_musdb_prob")
    if not args.gain_swell_prob:
        omit.add("gain_swell_prob")
    if not args.gain_step_prob:
        omit.add("gain_step_prob")
    if not args.gru_z_cap:
        omit.add("gru_z_cap")
    if not args.gru_z_weight:
        omit.add("gru_z_weight")
    if not args.tbptt_carry_prob:
        omit.add("tbptt_carry_prob")
    if not args.soft_f1_weight:
        omit.add("soft_f1_weight")
    if not args.clean_rev_prob:
        omit.add("clean_rev_prob")
    if not args.clean_sym_weight:
        omit.add("clean_sym_weight")
    if not experiment:
        omit.update(("init_weights", "clean_teacher", "teacher_weight"))
    calib_eval_seed = args.seed if args.eval_seed is None else args.eval_seed
    val_eval_seed = calib_eval_seed + 1
    train_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in omit}
    settings = {k: v for k, v in train_config.items() if k not in ("resume", "workers")}
    if checkpoint.exists():
        if not args.resume:
            parser.error(f"{checkpoint} already exists. Use --resume or choose a new output directory")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state["settings"].setdefault("validate_every", 0)
        if state["settings"] != settings or state["splits"] != splits or HSPEConfig.from_dict(state["model"]) != cfg:
            parser.error("Checkpoint settings, model or dataset split changed")
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_epoch = state["epoch"] + 1
        if pause_after is not None and first_epoch > pause_after:
            print(f"[HSPE] Already reached pause target {pause_after}", flush=True)
            return
        if first_epoch > args.epochs and all(
            (args.out / name).is_file() for name in ("weights.pt", "calibration.json", "validation.json")
        ):
            print("[HSPE] Training and validation already complete", flush=True)
            return
        print(f"[HSPE] Resuming at epoch {first_epoch}", flush=True)
        del state
    (args.out / "splits.json").write_text(json.dumps(splits) + "\n")
    config_path.write_text(
        json.dumps(
            {
                "preset": args.preset,
                "model": cfg.to_dict(),
                "train": train_config,
                "params": n_params,
            },
            indent=2,
        )
        + "\n"
    )

    swa_start = args.epochs - max(1, round(args.epochs * args.swa_tail)) + 1
    log_centers = model.log_pitch_centers
    max_epochs = 1 if args.dry_run else args.epochs

    log_path = args.out / "train_log.jsonl"
    if first_epoch > 1:
        rows = log_path.read_text().splitlines()[:first_epoch - 1]
        log_path.write_text("".join(row + "\n" for row in rows))
    margin_frames = int(round(args.margin_seconds * SAMPLE_RATE / cfg.hop_size))
    margin_samples = margin_frames * cfg.hop_size
    cold_rng = np.random.default_rng(args.seed + 7919)
    want_z = args.gru_z_cap > 0.0 and args.gru_z_weight > 0.0
    if want_z and not (0.0 < args.gru_z_cap < 1.0):
        parser.error("--gru-z-cap must be in (0, 1)")
    a_max = math.log(args.gru_z_cap / (1.0 - args.gru_z_cap)) if want_z else 0.0
    want_aux = want_z or args.tbptt_carry_prob > 0.0
    with open(log_path, "a" if first_epoch > 1 else "w") as log_fh:
        for epoch in range(first_epoch, max_epochs + 1):
            t0 = time.time()
            sampler.set_epoch(epoch)
            model.train()
            agg: Dict[str, List[float]] = {}
            steps = 0
            prev_h_bigru = None
            prev_h_conf = None
            tbptt_gen = torch.Generator(device=device)
            tbptt_gen.manual_seed(int(args.seed) + epoch * 1009)
            for aug in rendered_batches(
                loader, ctx_drop, cfg.hop_size, device, paired=teacher is not None, clean_rev_prob=args.clean_rev_prob
            ):
                opt.zero_grad(set_to_none=True)
                cold_cut = args.cold_start_prob > 0.0 and margin_frames > 0 and cold_rng.random() < args.cold_start_prob
                audio_in = aug["audio"][:, margin_samples:] if cold_cut else aug["audio"]
                pitch_tgt = aug["pitch"][:, margin_frames:] if cold_cut else aug["pitch"]
                h0_bigru = None
                h0_conf = None
                if args.tbptt_carry_prob > 0.0 and not cold_cut:
                    bsz = audio_in.shape[0]
                    keep = (torch.rand(bsz, device=device, generator=tbptt_gen) < args.tbptt_carry_prob)
                    perm = torch.randperm(bsz, device=device, generator=tbptt_gen)
                    if prev_h_bigru is not None and prev_h_bigru.shape[1] == bsz:
                        h0_bigru = (
                            prev_h_bigru[:, perm, :] * keep.to(prev_h_bigru.dtype).view(1, bsz, 1)
                        ).contiguous()
                    if prev_h_conf is not None and prev_h_conf.shape[1] == bsz:
                        h0_conf = (
                            prev_h_conf[:, perm, :] * keep.to(prev_h_conf.dtype).view(1, bsz, 1)
                        ).contiguous()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if teacher is not None:
                        with torch.no_grad():
                            clean_pitch, _, clean_voice = teacher(aug["clean"])
                            if cold_cut:
                                clean_pitch = clean_pitch[:, margin_frames:]
                                clean_voice = clean_voice[:, margin_frames:]
                    if want_aux:
                        plogits, clogits, vlogits, aux = model(
                            audio_in,
                            h0_bigru=h0_bigru,
                            h0_conf=h0_conf,
                            return_aux=True,
                            collect_z=want_z,
                        )
                        if aux["hn_bigru"] is not None:
                            prev_h_bigru = aux["hn_bigru"].detach()
                        if aux["hn_conf"] is not None:
                            prev_h_conf = aux["hn_conf"].detach()
                    else:
                        plogits, clogits, vlogits = model(audio_in)
                        aux = None
                    loss, m = compute_hspe_loss(
                        plogits,
                        clogits,
                        vlogits,
                        pitch_tgt,
                        log_centers,
                        decode_window=cfg.decode_window,
                        fine_cents_weight=args.fine_cents_weight,
                        velocity_weight=args.velocity_weight,
                        voicing_weight=args.voicing_weight,
                        soft_f1_weight=args.soft_f1_weight,
                        bpo=cfg.bpo,
                    )
                    if want_z and aux is not None and aux["az_list"]:
                        a_frame_max = max(a_max + 0.85, math.log(0.988 / 0.012))
                        z_terms = []
                        z_mean_max = 0.0
                        z_max_val = 0.0
                        for az in aux["az_list"]:
                            az_f = az.float()
                            mean_exc = torch.nn.functional.relu(az_f.mean(dim=1) - a_max)
                            frame_exc = torch.nn.functional.relu(az_f - a_frame_max)
                            z_terms.append(mean_exc.pow(2).mean() + 0.1 * frame_exc.pow(2).mean())
                            z_det = torch.sigmoid(az_f.detach())
                            z_mean_max = max(z_mean_max, float(z_det.mean(dim=1).amax().item()))
                            z_max_val = max(z_max_val, float(z_det.amax().item()))
                        z_pen = sum(z_terms)
                        loss = loss + args.gru_z_weight * z_pen
                        m["gru_z_pen"] = float(z_pen.detach())
                        m["gru_z_mean_max"] = z_mean_max
                        m["gru_z_max"] = z_max_val
                        m["loss"] = float(loss.detach())
                    if args.clean_sym_weight > 0.0 and not cfg.causal:
                        sym_rows = torch.nonzero(aug["sym_ok"], as_tuple=False).squeeze(-1)
                        if sym_rows.numel() >= 2:
                            nf_s = pitch_tgt.shape[1]
                            rev_in = _reverse_centered(audio_in[sym_rows], cfg.hop_size, nf_s)
                            rev_hb = _swap_bidir_h0(h0_bigru[:, sym_rows]) if h0_bigru is not None else None
                            rev_hc = _swap_bidir_h0(h0_conf[:, sym_rows]) if h0_conf is not None else None
                            plogits_rev, _, _ = model(rev_in, h0_bigru=rev_hb, h0_conf=rev_hc)
                            z1 = plogits[sym_rows].float()
                            z2 = plogits_rev.flip(1).float()
                            _, vmask = frame_masks(pitch_tgt[sym_rows])
                            if vmask.any():
                                lp1 = torch.nn.functional.log_softmax(z1[vmask], dim=-1)
                                lp2 = torch.nn.functional.log_softmax(z2[vmask], dim=-1)
                                sym_kl = 0.5 * (
                                    torch.nn.functional.kl_div(lp1, lp2, reduction="batchmean", log_target=True)
                                    + torch.nn.functional.kl_div(lp2, lp1, reduction="batchmean", log_target=True)
                                )
                                loss = loss + args.clean_sym_weight * sym_kl
                                m["sym_kl"] = float(sym_kl.detach())
                                m["loss"] = float(loss.detach())
                if teacher is not None:
                    distill, stats = distill_loss(
                        plogits, vlogits, clean_pitch, clean_voice, pitch_tgt,
                        log_centers, teacher.cfg.decode_window,
                        teacher_log_centers=teacher.log_pitch_centers,
                    )
                    loss = loss + args.teacher_weight * distill
                    m.update({key: float(value) for key, value in stats.items()})
                    m["supervised_loss"] = m["loss"]
                    m["loss"] = float(loss.detach())
                if not math.isfinite(m["loss"]):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {steps + 1}")
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                    opt.step()
                sched.step()
                steps += 1
                for k, v in m.items():
                    if not math.isnan(v):
                        agg.setdefault(k, []).append(v)
                if not args.dry_run and (steps == 10 or steps % 100 == 0):
                    print(f"[HSPE] epoch={epoch} step={steps}/{len(loader)} "
                          f"loss={np.mean(agg['loss'][-100:]):.4f} "
                          f"rpa50={np.mean(agg.get('rpa50', [0])[-100:]):.4f} "
                          f"elapsed={time.time()-t0:.1f}s", flush=True)


            if args.dry_run and steps != 2:
                raise RuntimeError(f"Expected two smoke-test steps, got {steps}")
            row = {k: round(sum(v) / len(v), 4) for k, v in agg.items()}
            if not args.dry_run and args.validate_every > 0 and epoch % args.validate_every == 0:
                # The fixed validation split is independent of benchmark and calibration.
                # Variable-length validation should not trigger fresh cuDNN searches.
                with torch.backends.cudnn.flags(enabled=True, benchmark=False, allow_tf32=True), torch.random.fork_rng(devices=[]):
                    scores = score_clips(cfg, model.state_dict(), validation, pools, rooms,
                                         device=device, seed=val_eval_seed)
                row["validation_raw"] = validation_metrics(*scores)
                torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()},
                           epochs_dir / f"raw_{epoch:04d}.pt")
            row.update(
                epoch=epoch,
                total=args.epochs,
                lr=round(opt.param_groups[0]["lr"], 6),
                seconds=round(time.time() - t0, 1),
            )
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[epoch {epoch:3d}/{max_epochs}] {row}", flush=True)

            if not args.dry_run and epoch >= swa_start:
                torch.save(
                    {"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}},
                    epochs_dir / f"epoch_{epoch:04d}.pt",
                )

            if not args.dry_run:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save({"epoch": epoch, "state_dict": model.state_dict(), "settings": settings,
                            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                            "scaler": scaler.state_dict(), "model": cfg.to_dict(), "splits": splits}, tmp)
                os.replace(tmp, checkpoint)
                if epoch == pause_after:
                    print(f"[HSPE] Paused after saving epoch {epoch}", flush=True)
                    return

    if args.dry_run:
        print("[HSPE] Dry-run succeeded cleanly!", flush=True)
        return

    del loader
    # Calibration uses hundreds of different clip lengths. Avoid a full cuDNN
    # algorithm search for every new shape and release cached training buffers.
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.empty_cache()
    swa_paths = [epochs_dir / f"epoch_{e:04d}.pt" for e in range(swa_start, args.epochs + 1)]
    print(f"[HSPE] Finalizing SWA over {len(swa_paths)} checkpoints ({swa_start}..{args.epochs})...", flush=True)
    soup = swa_average(swa_paths)
    soup = recalibrate_bn(
        cfg,
        soup,
        corpora,
        pools,
        rooms,
        workers=args.workers,
        ctx=ctx_drop,
        device=device,
        seed=args.seed,
        batch_size=args.batch_size,
        chunk_seconds=args.chunk_seconds,
        ctx_seconds=args.ctx_seconds,
        margin_seconds=args.margin_seconds,
    )
    soup, calib_info = calibrate_confidence(
        cfg, soup, calibration, pools, rooms, device=device, seed=calib_eval_seed
    )
    weights_path = args.out / "weights.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": soup, "calibration": calib_info}, weights_path)
    (args.out / "calibration.json").write_text(json.dumps(calib_info, indent=2) + "\n")
    print(f"[HSPE] Saved {weights_path} | calibration={calib_info}", flush=True)

    z, y, voiced = score_clips(cfg, soup, validation, pools, rooms, device, val_eval_seed)
    validation_info = validation_metrics(z, y, voiced)
    (args.out / "validation.json").write_text(json.dumps(validation_info, indent=2) + "\n")
    print(f"[HSPE] Held-out validation: {validation_info}", flush=True)

    if not args.keep_epoch_ckpts:
        for p in swa_paths:
            p.unlink(missing_ok=True)
        try:
            epochs_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
