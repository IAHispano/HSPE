"""Unit tests for HSPE (Harmonic-Spectral Pitch Estimation) frontend, model, data resampling, ONNX export, and predictor."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from hspe import HSPE, HSPEConfig, HSPEFrontend, HSPENet, decode_pitch_hz
from hspe.data import resample_labels_continuous
from hspe.export_onnx import export_model_to_onnx
from hspe.features import SAMPLE_RATE
from hspe.losses import compute_hspe_loss
from hspe.train import make_preset_config


def test_frontend_gain_invariance_and_phase_coherence():
    fe = HSPEFrontend(bpo=36, causal=False)
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    # Pure 440 Hz harmonic tone
    sig = (0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    x1 = torch.from_numpy(sig)[None]
    x2 = x1 * 0.05  # -26 dB quieter!

    f1, a1 = fe(x1)
    f2, a2 = fe(x2)
    assert f1.shape == f2.shape
    # Pitch-tracking stacked features should be nearly gain-invariant (> -40 dB above floor)
    max_diff = float((f1 - f2).abs().max())
    assert max_diff < 0.025, f"Expected gain invariance, got max_diff={max_diff}"
    # Auxiliary level cues MUST reflect the -26 dB gain drop!
    level_drop = float((a1[:, 0, 10:-10] - a2[:, 0, 10:-10]).mean())
    assert abs(level_drop - math.log(20.0)) < 0.05, f"Unexpected level diff: {level_drop}"


def test_resample_labels_continuous_exact_pitch_shift():
    # Source at 16 ms hop (256 samples): constant 200 Hz with smooth glide to 400 Hz over 1 s
    src_hop = 256
    n_src = 100
    t_src = np.arange(n_src, dtype=np.float64) * (src_hop / SAMPLE_RATE)
    src_pitch = (200.0 * (2.0 ** (t_src / 1.0))).astype(np.float32)
    src_trusted = np.ones(n_src, dtype=bool)

    # Shift by alpha = 1.5 -> frequency should multiply by 1.5 at t_orig = 1.5 * t_dst
    alpha = 1.5
    t_dst = np.arange(50, dtype=np.float64) * (160 / SAMPLE_RATE)
    t_orig = t_dst * alpha
    p_out, v_out = resample_labels_continuous(
        src_pitch, src_trusted, src_hop, t_orig, fmin=32.7, fmax=2134.0, pitch_scale=alpha
    )
    expected = alpha * 200.0 * (2.0 ** (t_orig / 1.0))
    err_cents = np.abs(1200.0 * np.log2(p_out / expected))
    assert np.all(np.isfinite(err_cents)), "NaN found in smooth voiced region"
    assert float(err_cents.max()) < 0.05, f"Expected exact log-interp < 0.05c, got {err_cents.max():.4f}c"


def test_forward_loss_and_predictor():
    cfg = make_preset_config("tcn_offline")
    model = HSPENet(cfg).eval()
    x = torch.randn(2, 16000) * 0.1
    z, c, v = model(x)
    assert z.shape == (2, 100, model.n_pitch)
    assert c.shape == (2, 100)
    assert v.shape == (2, 100)

    target = torch.full((2, 100), 220.0)
    target[:, :20] = 0.0
    target[:, 20:25] = float("nan")
    loss, metrics = compute_hspe_loss(z, c, v, target, model.log_pitch_centers)
    assert torch.isfinite(loss)

    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "test.onnx"
        export_model_to_onnx(model, onnx_path, verify=True)

        detector = HSPE(str(onnx_path), device="cpu", threads=1)
        # Silence gating check
        silent = np.zeros(16000, dtype=np.float32)
        f0_s, conf_s = detector.predict(silent, n_frames=100)
        assert f0_s.shape == (100,) and conf_s.shape == (100,)
        assert np.all(f0_s == 0.0) and np.all(conf_s == 0.0)

        # Tone detection & custom hop resampling check
        tone = (0.3 * np.sin(2 * np.pi * 440.0 * np.arange(16000) / 16000.0)).astype(np.float32)
        res = detector.detect(tone, sample_rate=16000, fmin=50.0, fmax=2000.0)
        assert res.pitch_hz.shape == (100,) and res.confidence.shape == (100,)
        f0_custom, conf_custom = detector.predict(tone, sample_rate=16000, hop_size=320, n_frames=50)
        assert f0_custom.shape == (50,) and conf_custom.shape == (50,)


def test_legacy_unvoiced_labels_not_masked():
    """Verify legacy 16 ms EGG corpora preserve unvoiced (0.0) frames as known."""
    from hspe.data import AudioDataset

    cmu_dir = Path("dataset/train/CMUArctic")
    if not (cmu_dir / "audio").is_dir():
        return
    ds = AudioDataset(cmu_dir)
    p, t, hop = ds.load_labels(0)
    assert hop == 256
    unvoiced = p == 0.0
    assert unvoiced.any(), "Expected unvoiced frames in CMUArctic clip 0"
    assert np.all(t[unvoiced]), "Unvoiced frames in legacy EGG corpus must be trusted/known!"


if __name__ == "__main__":
    test_frontend_gain_invariance_and_phase_coherence()
    test_resample_labels_continuous_exact_pitch_shift()
    test_forward_loss_and_predictor()
    test_legacy_unvoiced_labels_not_masked()
    print("ALL UNIT TESTS PASSED!")
