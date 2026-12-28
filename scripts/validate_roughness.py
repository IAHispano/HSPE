"""Screen checkpoints against fixed validation clips before benchmarking.

Run from the repository root with python -m scripts.validate_roughness.
Each clip receives the same four conditions across checkpoints.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hspe import augment
from hspe.data import any_voiced, collate_fn, load_fixed_splits, resample_labels_continuous
from hspe.features import C1_HZ, SAMPLE_RATE, DEFAULT_HOP_SIZE
from hspe.losses import frame_masks
from hspe.model import HSPEConfig, HSPENet, decode_pitch_hz
from scripts.eval_subharmonic import apply_subharmonic

CONDITIONS = ("clean", "degraded", "period_2", "period_3")


def examples(dataset, split, device):
    _, _, validation = load_fixed_splits(dataset, split, preset="full")
    pools, rooms = augment.load_pools(str(dataset / "augmentation"))
    seed = augment.item_seed(43, augment.SALT_CALIB)
    rng = np.random.default_rng(seed)
    hop = DEFAULT_HOP_SIZE
    for d, (ds, _) in enumerate(validation):
        for i in rng.choice(len(ds), size=min(120, len(ds)), replace=False):
            pitch, trusted, src_hop = ds.load_labels(int(i))
            n = min(600, len(pitch) * src_hop // hop)
            if n < 10:
                continue
            audio = ds.read_audio(int(i), 0, n * hop)
            if len(audio) < n * hop or np.mean(audio**2) < augment.POWER_FLOOR:
                continue
            times = np.arange(n) * (hop / SAMPLE_RATE)
            truth, voiced = resample_labels_continuous(
                pitch, trusted, src_hop, times, fmin=C1_HZ, fmax=2134.0
            )
            sample = dict(audio=audio, pitch=truth, periodicity=voiced)
            sample.update(augment.draw_augmentation(
                pools, rooms, seed, (d, int(i)), len(audio), any_voiced(voiced)
            ))
            batch = {k: v.to(device) for k, v in collate_fn([sample]).items()}
            degraded = augment.render(batch, 0, hop_size=hop)
            variants = [audio, degraded[0].cpu().numpy(),
                        apply_subharmonic(audio, truth, 2, .25),
                        apply_subharmonic(audio, truth, 3, .30, .5)]
            yield torch.tensor(np.stack(variants), device=device), torch.tensor(truth, device=device)


def counts(pred, confidence_logits, truth):
    known, voiced = frame_masks(truth)
    detected = (confidence_logits >= 0) & known
    err = 1200 * torch.log2(pred / truth)
    lower = ((err + 1200).abs() < 100) | ((err + 1902).abs() < 100)
    return torch.stack([
        2 * (detected & voiced & (err.abs() <= 50)).sum(1),
        detected.sum(1) + voiced.sum(),
        (detected & voiced & ((err - 1200).abs() < 100)).sum(1),
        (detected & voiced & lower).sum(1),
        voiced.sum().expand(pred.shape[0]),
    ], dim=1)


@torch.inference_mode()
def evaluate(paths, dataset, split, device):
    models = {}
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = HSPEConfig.from_dict(ckpt["config"])
        if (cfg.hop_size, cfg.sample_rate, cfg.fmin, cfg.fmax_pitch) != (
            DEFAULT_HOP_SIZE, SAMPLE_RATE, C1_HZ, 2134.
        ):
            raise ValueError(f"{path} uses a different evaluation grid")
        model = HSPENet(cfg).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])
        models[str(path)] = model
    totals = {name: torch.zeros((len(CONDITIONS), 5), device=device, dtype=torch.long)
              for name in models}
    clips = 0
    for audio, truth in examples(dataset, split, device):
        clips += 1
        for name, model in models.items():
            logits, confidence, _ = model(audio)
            pred, _ = decode_pitch_hz(logits, model.log_pitch_centers, model.cfg.decode_window)
            n = min(len(truth), pred.shape[1])
            totals[name] += counts(pred[:, :n], confidence[:, :n], truth[:n])
    results = {}
    for name, total in totals.items():
        results[name] = {}
        for condition, (hits2, denom, up, lower, frames) in zip(CONDITIONS, total.tolist()):
            if not frames:
                raise ValueError("No reference-voiced frames")
            results[name][condition] = dict(pitch_f1=hits2 / denom, octave_up=up / frames,
                                            half_or_third=lower / frames, voiced_frames=frames)
    return {"clips": clips, "models": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--dataset", type=Path, default=Path("dataset/train"))
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = evaluate(args.weights, args.dataset, args.split, device)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
