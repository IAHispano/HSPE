"""Multi-objective pitch, micro-cents, velocity, correctness, and distillation losses."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .model import HSPEConfig, HSPENet, decode_pitch_hz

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
    soft_f1_weight: float = 0.0,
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
        if soft_f1_weight > 0.0:
            p_corr = torch.sigmoid(c_log[known])
            soft_tp = (p_corr * ctarget[known]).sum()
            soft_f1 = (2.0 * soft_tp + 1e-6) / (p_corr.sum() + vtarget[known].sum() + 1e-6)
            loss = loss + soft_f1_weight * (1.0 - soft_f1)
            metrics["soft_f1"] = float(soft_f1.detach())
        with torch.no_grad():
            metrics["corr_loss"] = float(corr_loss)
            metrics["voic_loss"] = float(voic_loss)
            metrics["corr_acc"] = float(((c_log[known] > 0) == (ctarget[known] >= 0.5)).float().mean())
    metrics["loss"] = float(loss.detach())
    return loss, metrics


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over masked positions, returning a differentiable zero when empty."""
    return values.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


def load_source(path: Path, splits: dict, cfg: HSPEConfig, *, teacher: bool):
    """Load a frozen teacher or warm-start checkpoint verified against the same held-out splits."""
    run = path.parent.parent if path.parent.name == "epochs" else path.parent
    if json.loads((run / "splits.json").read_text()) != splits:
        raise ValueError(f"{path}: source and student dataset splits differ")
    data = path.read_bytes()
    source = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if "config" not in source:
        raise ValueError(f"{path}: expected a raw validation checkpoint or final weights")
    source_cfg = HSPEConfig.from_dict(source["config"])
    if teacher:
        # Trunk and log-frequency density (bpo) may differ (e.g. offline B=36 teacher -> fast B=24 student).
        for key in ("sample_rate", "hop_size", "fmin", "fmax_pitch"):
            if getattr(source_cfg, key) != getattr(cfg, key):
                raise ValueError(f"{path}: incompatible teacher {key}")
    else:
        src_d = source_cfg.to_dict()
        tgt_d = cfg.to_dict()
        for opt_k in ("gru_clip", "bounded_horizon", "local_offline_rms"):
            src_d.pop(opt_k, None)
            tgt_d.pop(opt_k, None)
        if src_d != tgt_d or "calibration" in source:
            raise ValueError(f"{path}: initialize from raw weights of the same preset")
    with torch.random.fork_rng(devices=[]):
        net = HSPENet(source_cfg)
    net.load_state_dict(source["state_dict"])
    return net.eval().requires_grad_(False), hashlib.sha256(data).hexdigest()


def _project_teacher_probs(
    teacher_probs: torch.Tensor,
    teacher_log_centers: torch.Tensor,
    student_log_centers: torch.Tensor,
) -> torch.Tensor:
    """Mass-preserving linear projection of teacher pitch distribution onto student log-Hz bins."""
    t_lc = teacher_log_centers.to(device=teacher_probs.device, dtype=torch.float32)
    s_lc = student_log_centers.to(device=teacher_probs.device, dtype=torch.float32)
    n_s = s_lc.numel()
    idx = (torch.searchsorted(s_lc, t_lc.contiguous(), right=True) - 1).clamp(0, n_s - 2)
    lo = s_lc[idx]
    hi = s_lc[idx + 1]
    frac = ((t_lc - lo) / (hi - lo)).clamp(0.0, 1.0)
    proj = torch.zeros(t_lc.numel(), n_s, device=teacher_probs.device, dtype=torch.float32)
    rows = torch.arange(t_lc.numel(), device=teacher_probs.device)
    proj[rows, idx] = 1.0 - frac
    proj[rows, idx + 1] = frac
    mapped = torch.matmul(teacher_probs, proj).clamp_min(1e-12)
    return mapped / mapped.sum(dim=-1, keepdim=True)


def distill_loss(
    student_pitch: torch.Tensor,
    student_voice: torch.Tensor,
    teacher_pitch: torch.Tensor,
    teacher_voice: torch.Tensor,
    target: torch.Tensor,
    log_centers: torch.Tensor,
    decode_window: int = 1,
    teacher_log_centers: torch.Tensor | None = None,
):
    """Cross-resolution clean-view teacher distillation verified against ground-truth labels."""
    t_lc = log_centers if teacher_log_centers is None else teacher_log_centers
    with torch.no_grad():
        known, voiced = frame_masks(target)
        teacher_pitch = teacher_pitch.detach().float()
        clean_hz, _ = decode_pitch_hz(teacher_pitch, t_lc, decode_window)
        pitch_ok = voiced & (cents_error(clean_hz, target) <= 50)
        teacher_voice = teacher_voice.detach().float()
        voice_ok = known & ((teacher_voice >= 0) == voiced)
        if teacher_pitch.shape[-1] == student_pitch.shape[-1]:
            clean_logp = teacher_pitch.log_softmax(-1)
        else:
            clean_p = _project_teacher_probs(teacher_pitch.softmax(-1), t_lc, log_centers)
            clean_logp = clean_p.log()
        voice_prob = teacher_voice.sigmoid()

    kl = F.kl_div(
        student_pitch.float().log_softmax(-1),
        clean_logp,
        reduction="none",
        log_target=True,
    ).sum(-1)
    voice_bce = F.binary_cross_entropy_with_logits(
        student_voice.float(), voice_prob, reduction="none"
    )
    pitch_loss = masked_mean(kl, pitch_ok)
    voice_loss = masked_mean(voice_bce, voice_ok)
    return pitch_loss + 0.25 * voice_loss, {
        "teacher_kl": pitch_loss.detach(),
        "teacher_voice_bce": voice_loss.detach(),
        "teacher_pitch_coverage": pitch_ok.sum() / voiced.sum().clamp_min(1),
        "teacher_voice_coverage": voice_ok.sum() / known.sum().clamp_min(1),
    }
