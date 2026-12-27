"""Optional HSPE v2 training objectives. No inference-time modules or parameters."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .losses import cents_error, frame_masks
from .model import HSPEConfig, HSPENet, decode_pitch_hz


def load_source(path: Path, splits: dict, cfg: HSPEConfig, *, teacher: bool):
    """Load a frozen source from a run with the same held-out recordings."""
    run = path.parent.parent if path.parent.name == "epochs" else path.parent
    if json.loads((run / "splits.json").read_text()) != splits:
        raise ValueError(f"{path}: source and student dataset splits differ")
    data = path.read_bytes()
    source = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if "config" not in source:
        raise ValueError(
            f"{path}: expected a raw validation checkpoint or final weights"
        )
    source_cfg = HSPEConfig.from_dict(source["config"])
    if teacher:
        # The trunk and grid density (bpo) can differ, including offline teacher -> fast causal student.
        for key in ("sample_rate", "hop_size", "fmin", "fmax_pitch"):
            if getattr(source_cfg, key) != getattr(cfg, key):
                raise ValueError(f"{path}: incompatible teacher {key}")
    elif source_cfg != cfg or "calibration" in source:
        raise ValueError(f"{path}: initialize from raw weights of the same preset")
    # Keep student initialization and the data loader RNG identical across ablations.
    with torch.random.fork_rng(devices=[]):
        net = HSPENet(source_cfg)
    net.load_state_dict(source["state_dict"])
    return net.eval().requires_grad_(False), hashlib.sha256(data).hexdigest()


def masked_mean(values, mask):
    """Empty selections give a differentiable zero."""
    return values.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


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
    student_pitch,
    student_voice,
    teacher_pitch,
    teacher_voice,
    target,
    log_centers,
    decode_window=1,
    teacher_log_centers=None,
):
    """Trust verified clean pitch and voicing separately. Never copy correctness."""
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


def interval_loss(pitch_logits, target, bpo, lags=(1, 3, 6, 12)):
    """Negative log likelihood of signed pitch changes over continuously voiced spans.

    For displacement d, sum p_t(k) * p_{t+lag}(k+d) over all in-range k.
    Evaluate only the two displacements bracketing the reference interval.
    Unlike a local velocity penalty, this also gives gradients on octave errors.
    """
    logp = pitch_logits.float().log_softmax(-1)
    voiced = target > 0
    log_hz = torch.where(voiced, target.float(), 1.0).log2()
    gaps = F.pad((~voiced).int().cumsum(1), (1, 0))
    bins = logp.size(-1)
    grid = torch.arange(bins, device=logp.device)
    total = logp[..., :0].sum()  # differentiable zero even if no lag fits
    count = logp.new_zeros(())
    for lag in lags:
        if lag <= 0:
            raise ValueError("Interval lags must be positive")
        if lag >= logp.size(1):
            continue
        valid = gaps[:, lag + 1 :] == gaps[:, : -lag - 1]
        delta = ((log_hz[:, lag:] - log_hz[:, :-lag]) * bpo).clamp(1 - bins, bins - 1)
        lower = delta.floor()
        # At either grid edge clamp both displacements to a valid diagonal.
        # This avoids logsumexp over all -inf on masked pairs and integral endpoints.
        costs = []
        for offset in (lower, (lower + 1).clamp_max(bins - 1)):
            idx = grid + offset.long().unsqueeze(-1)
            other = logp[:, lag:].gather(-1, idx.clamp(0, bins - 1))
            joint = (logp[:, :-lag] + other).masked_fill(
                (idx < 0) | (idx >= bins), -torch.inf
            )
            costs.append(-joint.logsumexp(-1))
        nll = torch.lerp(costs[0], costs[1], delta - lower)
        total = total + nll.masked_fill(~valid, 0.0).sum()
        count = count + valid.sum()
    return total / count.clamp_min(1)
