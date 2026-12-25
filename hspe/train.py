"""Training pipeline for HSPE (Harmonic-Spectral Pitch Estimation) (AMP BF16/FP16, SWA, BN recalibration, Platt calibration).

Provides declarative presets for controlled ablations and full offline/realtime training:
  - tcn_offline   : Candidate A flagship (B=36, 100Hz, exact harmonic+valley stack, phase/IFD,
                    dilated TimeSym TCN + FiLM, rich confidence head, ~170k params)
  - tcn_b48       : Higher-res B=48 (25c/bin) variant
  - tcn_no_phase  : Ablation without phase coherence / IFD
  - tcn_bigru     : Ablation adding lightweight FrequencySubsampleBiGRU on top of TCN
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
from .augment import POWER_FLOOR, SALT_BN_RECAL, SALT_CALIB, item_seed
from .data import (
    any_voiced,
    build_loader,
    collate_fn,
    load_corpora,
    resample_labels_continuous,
)
from .features import C1_HZ, DEFAULT_HOP_SIZE, SAMPLE_RATE
from .losses import cents_error, compute_hspe_loss, frame_masks
from .model import HSPEConfig, HSPENet, decode_pitch_hz
from .pools import load_pools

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
    if preset == "tcn_bigru":
        return HSPEConfig(
            bpo=36,
            channels=24,
            proj_channels=8,
            conf_channels=32,
            phase_windows=(960,),
            causal=False,
            use_bigru=True,
            bigru_hidden=96,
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


def augment_batch(batch: dict, ctx: int, hop_size: int, device: torch.device) -> dict:
    moved = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    return {
        "audio": augment.render(moved, ctx, hop_size=hop_size),
        "pitch": moved["pitch"],
    }


def rendered_batches(loader, ctx: int, hop_size: int, device: torch.device):
    queue: Queue = Queue(maxsize=2)

    def work():
        try:
            for batch in loader:
                queue.put(augment_batch(batch, ctx, hop_size, device))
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


def calibrate_confidence(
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
) -> Tuple[dict, dict]:
    """Platt-calibrate correctness_out so confidence >= 0.5 hits the F1-optimal operating point."""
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
    parser.add_argument("--margin-seconds", type=float, default=0.4)
    parser.add_argument("--pitch-shift-prob", type=float, default=0.45)
    parser.add_argument("--fine-cents-weight", type=float, default=0.35)
    parser.add_argument("--velocity-weight", type=float, default=0.15)
    parser.add_argument("--voicing-weight", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    parser.add_argument("--keep-epoch-ckpts", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run 2 steps only to verify pipeline without training")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_preset_config(args.preset)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = HSPENet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf_l, rf_r = model.receptive_field_frames()
    print(
        f"[HSPE] preset={args.preset} params={n_params:,} bpo={cfg.bpo} "
        f"n_pitch={model.n_pitch} hop={cfg.hop_size} causal={cfg.causal} "
        f"neural_rf=(-{rf_l*10}ms, +{rf_r*10}ms)",
        flush=True,
    )

    corpora = load_corpora(args.dataset, preset=args.corpora)
    pools, rooms = load_pools(str(args.dataset / "augmentation"))
    print(
        "[HSPE] corpora="
        + ", ".join(f"{ds.name}({len(ds)}:{w:.2f})" for ds, w in corpora),
        flush=True,
    )

    loader, sampler = build_loader(
        seed=args.seed,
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
        epoch_samples=args.batch_size * 3 if args.dry_run else args.epoch_samples,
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
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "preset": args.preset,
                "model": cfg.to_dict(),
                "train": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "params": n_params,
            },
            indent=2,
        )
        + "\n"
    )

    swa_start = args.epochs - max(1, round(args.epochs * args.swa_tail)) + 1
    log_centers = model.log_pitch_centers
    max_epochs = 1 if args.dry_run else args.epochs

    with open(args.out / "train_log.jsonl", "w") as log_fh:
        for epoch in range(1, max_epochs + 1):
            t0 = time.time()
            sampler.set_epoch(epoch)
            model.train()
            agg: Dict[str, List[float]] = {}
            steps = 0
            for aug in rendered_batches(loader, ctx_drop, cfg.hop_size, device):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    plogits, clogits, vlogits = model(aug["audio"])
                    loss, m = compute_hspe_loss(
                        plogits,
                        clogits,
                        vlogits,
                        aug["pitch"],
                        log_centers,
                        decode_window=cfg.decode_window,
                        fine_cents_weight=args.fine_cents_weight,
                        velocity_weight=args.velocity_weight,
                        voicing_weight=args.voicing_weight,
                        bpo=cfg.bpo,
                    )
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
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                steps += 1
                for k, v in m.items():
                    if not math.isnan(v):
                        agg.setdefault(k, []).append(v)
                if args.dry_run and steps >= 2:
                    break

            row = {k: round(sum(v) / len(v), 4) for k, v in agg.items()}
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

    if args.dry_run:
        print("[HSPE] Dry-run succeeded cleanly!", flush=True)
        return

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
        cfg, soup, corpora, pools, rooms, device=device, seed=args.seed
    )
    weights_path = args.out / "weights.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": soup, "calibration": calib_info}, weights_path)
    (args.out / "calibration.json").write_text(json.dumps(calib_info, indent=2) + "\n")
    print(f"[HSPE] Saved {weights_path} | calibration={calib_info}", flush=True)

    if not args.keep_epoch_ckpts:
        for p in swa_paths:
            p.unlink(missing_ok=True)
        try:
            epochs_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
