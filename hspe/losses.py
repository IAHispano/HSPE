"""Multi-objective pitch, micro-cents, velocity, and calibrated correctness losses."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .model import decode_pitch_hz

LOG_FLOOR_HZ = 1e-6


def frame_masks(pitch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (known_mask, voiced_known_mask) from pitch tensor (NaN=unknown, 0=unvoiced, >0=Hz)."""
    known = ~torch.isnan(pitch)
    return known, known & (pitch > 0.0)


def cents_error(pred_hz: torch.Tensor, target_hz: torch.Tensor) -> torch.Tensor:
    """Absolute pitch error in cents."""
    return 1200.0 * (
        torch.log2(pred_hz.double().clamp_min(LOG_FLOOR_HZ))
        - torch.log2(target_hz.double().clamp_min(LOG_FLOOR_HZ))
    ).abs()


def compute_hspe_loss(
    pitch_logits: torch.Tensor,
    corr_logits: torch.Tensor,
    voic_logits: torch.Tensor,
    pitch_target: torch.Tensor,
    log_centers: torch.Tensor,
    decode_window: int = 1,
    correctness_tol_cents: float = 50.0,
    correctness_weight: float = 1.0,
    voicing_weight: float = 0.25,
    fine_cents_weight: float = 0.35,
    velocity_weight: float = 0.15,
    octave_penalty_weight: float = 0.0,
    bpo: int = 36,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute combined loss optimizing BOTH Pitch F1@50c AND <10c / vibrato precision.

    Components:
      1. Exact 2-bin linear-interpolation cross-entropy on log-frequency bins.
      2. Direct differentiable local-softmax continuous cents Huber loss (pushes <10c & <25c!).
      3. First-order pitch velocity (delta-cents) loss on consecutive voiced frames
         (sharpens vibrato slopes and prevents single-frame jitter!).
      4. Correctness BCE: Pr(voiced AND |err| <= 50c) — directly optimizes Pitch F1!
      5. Auxiliary Voicing BCE: Pr(voiced) — stabilizes voicing representation early in training.
    """
    device = pitch_logits.device
    nbins = log_centers.numel()
    lc_f32 = log_centers.to(device=device, dtype=torch.float32)

    # Always compute loss in float32 for AMP precision
    z = pitch_logits.float()
    c_log = corr_logits.float()
    v_log = voic_logits.float()
    target = pitch_target.float()

    known, valid = frame_masks(target)
    pred_hz, _ = decode_pitch_hz(z, log_centers, decode_window=decode_window)

    with torch.no_grad():
        err = cents_error(pred_hz, target)
        ctarget = (valid & (err <= correctness_tol_cents)).float()
        vtarget = valid.float()

    metrics: Dict[str, float] = {}

    if valid.any():
        vl = z[valid]
        lp = torch.log(target[valid].clamp_min(LOG_FLOOR_HZ))
        with torch.no_grad():
            k = (torch.searchsorted(lc_f32, lp.contiguous(), right=True) - 1).clamp(0, nbins - 2)
            lo = lc_f32[k]
            frac = ((lp - lo) / (lc_f32[k + 1] - lo)).clamp(0.0, 1.0)
        ls = F.log_softmax(vl, dim=-1)
        pitch_ce = -(
            (1.0 - frac) * ls.gather(1, k[:, None]).squeeze(1)
            + frac * ls.gather(1, (k + 1)[:, None]).squeeze(1)
        ).mean()

        # Differentiable local-window fine cents Huber loss (only on frames within 150c so
        # gross outliers are handled cleanly by global CE without destabilizing local grads)
        pred_log = torch.log(pred_hz.clamp_min(LOG_FLOOR_HZ)).float()
        tgt_log = torch.log(target.clamp_min(LOG_FLOOR_HZ)).float()
        signed_cents = (1200.0 / math.log(2.0)) * (pred_log - tgt_log)
        near_mask = valid & (err <= 150.0)
        if fine_cents_weight > 0.0 and near_mask.any():
            # Huber delta = 10 cents -> quadratic under 10c, linear above, normalized by 50c
            fine_loss = F.huber_loss(
                signed_cents[near_mask] / 50.0,
                torch.zeros_like(signed_cents[near_mask]),
                delta=0.2,
            )
        else:
            fine_loss = torch.tensor(0.0, device=device)

        # Temporal velocity consistency loss on consecutive voiced frames (vibrato & smoothness!)
        pair_valid = near_mask[:, 1:] & near_mask[:, :-1]
        if velocity_weight > 0.0 and pair_valid.any():
            d_pred = (1200.0 / math.log(2.0)) * (pred_log[:, 1:] - pred_log[:, :-1])
            d_tgt = (1200.0 / math.log(2.0)) * (tgt_log[:, 1:] - tgt_log[:, :-1])
            # Ignore huge melodic jumps (> 300 cents in 10 ms)
            smooth_pair = pair_valid & (d_tgt.abs() < 300.0)
            if smooth_pair.any():
                vel_loss = F.huber_loss(
                    (d_pred[smooth_pair] - d_tgt[smooth_pair]) / 50.0,
                    torch.zeros_like(d_pred[smooth_pair]),
                    delta=0.2,
                )
            else:
                vel_loss = torch.tensor(0.0, device=device)
        else:
            vel_loss = torch.tensor(0.0, device=device)

        # Optional explicit octave-error penalty on probability mass at +/- 1 octave
        if octave_penalty_weight > 0.0:
            probs = ls.exp()
            k_down = k - bpo
            k_up = k + bpo
            oct_mass = torch.zeros_like(frac)
            m_dn = k_down >= 0
            if m_dn.any():
                oct_mass[m_dn] += probs[m_dn].gather(1, k_down[m_dn, None]).squeeze(1)
            m_up = k_up < nbins
            if m_up.any():
                oct_mass[m_up] += probs[m_up].gather(1, k_up[m_up, None]).squeeze(1)
            oct_loss = oct_mass.mean()
        else:
            oct_loss = torch.tensor(0.0, device=device)

        with torch.no_grad():
            ev = err[valid]
            metrics["rpa50"] = float((ev <= 50.0).float().mean())
            metrics["rpa10"] = float((ev <= 10.0).float().mean())
            metrics["rpa25"] = float((ev <= 25.0).float().mean())
    else:
        pitch_ce = torch.tensor(0.0, device=device, requires_grad=True)
        fine_loss = torch.tensor(0.0, device=device)
        vel_loss = torch.tensor(0.0, device=device)
        oct_loss = torch.tensor(0.0, device=device)
        metrics["rpa50"] = float("nan")
        metrics["rpa10"] = float("nan")
        metrics["rpa25"] = float("nan")

    loss = (
        pitch_ce
        + fine_cents_weight * fine_loss
        + velocity_weight * vel_loss
        + octave_penalty_weight * oct_loss
    )
    metrics["pitch_ce"] = float(pitch_ce.detach())
    metrics["fine_loss"] = float(fine_loss.detach())
    metrics["vel_loss"] = float(vel_loss.detach())

    if known.any():
        corr_loss = F.binary_cross_entropy_with_logits(c_log[known], ctarget[known])
        voic_loss = F.binary_cross_entropy_with_logits(v_log[known], vtarget[known])
        loss = loss + correctness_weight * corr_loss + voicing_weight * voic_loss
        with torch.no_grad():
            metrics["corr_loss"] = float(corr_loss)
            metrics["voic_loss"] = float(voic_loss)
            metrics["corr_acc"] = float(((c_log[known] > 0) == (ctarget[known] >= 0.5)).float().mean())
    metrics["loss"] = float(loss.detach())
    return loss, metrics
