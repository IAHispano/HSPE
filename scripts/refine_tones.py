"""Refine HSPE-Fast on exact tones while matching its outputs on the training split.

Run with python -m scripts.refine_tones BASE_RUN OUTPUT. BASE_RUN must contain
the calibrated Fast weights and the split manifest from the fine-tuning run.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from hspe.export_onnx import export_model_to_onnx
from hspe.losses import compute_hspe_loss
from hspe.model import HSPEConfig, HSPENet

FRAMES = 160
SAMPLES = FRAMES * 160
REPLAY = 12
STEPS = 200
SEED = 302


def batch(dataset, splits, rng):
    audio = []
    folders = list(splits)
    for i in range(REPLAY):
        ds = folders[rng.integers(len(folders))]
        pick = rng.choice(splits[ds])
        with sf.SoundFile(dataset / ds / "audio" / f"{pick:07d}.flac") as source:
            if source.samplerate != 16000 or source.channels != 1:
                raise ValueError(f"Expected 16 kHz mono in {source.name}")
            source.seek(rng.integers(max(1, len(source) - SAMPLES)))
            x = source.read(SAMPLES, dtype="float32", fill_value=0)
        if i % 2 == 0:
            x += rng.standard_normal(len(x)).astype("float32") * (rng.uniform(.01, 1.) * np.std(x))
        audio.append(x)

    frequencies = []
    t = np.arange(SAMPLES) / 16000
    for _ in range(4):
        hz = np.exp(rng.uniform(np.log(65), np.log(1400)))
        amplitudes = rng.uniform(.7, 1.3, 9) / np.arange(1, 10) ** rng.uniform(.5, 1.6)
        count = min(rng.choice([1, 1, 1, 2, 3, 4, 5, 6, 8, 9]), int(7750 / hz))
        phase = rng.uniform(0, 2 * np.pi, count)
        wave = sum(amplitudes[j] * np.sin(2 * np.pi * hz * (j + 1) * t + phase[j]) for j in range(count))
        wave = wave / np.max(np.abs(wave)) * np.exp(rng.uniform(-4, -.1))
        audio.append(wave.astype("float32"))
        frequencies.append(hz)
    return torch.from_numpy(np.stack(audio)), torch.tensor(frequencies, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/train"))
    args = parser.parse_args()
    obj = torch.load(args.base / "weights.pt", map_location="cpu", weights_only=True)
    cfg = HSPEConfig.from_dict(obj["config"])
    if not cfg.causal or cfg.hop_size != 160 or cfg.sample_rate != 16000:
        parser.error("Expected a Fast checkpoint with 16 kHz audio and 160-sample hop")
    splits = json.loads((args.base / "splits.json").read_text())["train"]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Keep BatchNorm statistics fixed while updating the trainable parameters.
    model = HSPENet(cfg).eval()
    model.load_state_dict(obj["state_dict"])
    model.to(device)
    teacher = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(1, STEPS + 1):
        audio, tones = batch(args.dataset, splits, rng)
        x = audio.to(device)
        y = tones.to(device)[:, None].expand(-1, FRAMES)
        with torch.no_grad():
            teacher_pitch, teacher_conf, _ = teacher(x[:REPLAY])
        pitch, conf, voice = model(x)
        kl = F.kl_div(pitch[:REPLAY].log_softmax(-1), teacher_pitch.softmax(-1), reduction="none")
        preserve = kl.sum(-1).mean() + .25 * F.mse_loss(conf[:REPLAY], teacher_conf)
        tone_loss, metrics = compute_hspe_loss(
            pitch[REPLAY:], conf[REPLAY:], voice[REPLAY:], y, model.log_pitch_centers,
            decode_window=cfg.decode_window, bpo=cfg.bpo,
        )
        opt.zero_grad(set_to_none=True)
        (preserve + .06 * tone_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
        opt.step()
        scheduler.step()
        if step % 20 == 0:
            print(step, float(preserve.detach()), float(tone_loss.detach()), metrics["rpa50"], flush=True)
        if step in (80, STEPS):
            dest = args.output / f"fast_replay_{step}"
            dest.mkdir(exist_ok=True, parents=True)
            net = copy.deepcopy(model).cpu()
            torch.save(dict(obj, state_dict=net.state_dict(), refinement_steps=step), dest / "weights.pt")
            info = export_model_to_onnx(net, dest / "model.onnx", verify=True)
            (dest / "export.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
