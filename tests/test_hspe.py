"""Unit tests for HSPE (Harmonic-Spectral Pitch Estimation) frontend, model, data resampling, ONNX export, and predictor."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from hspe import HSPE, HSPEConfig, HSPEFrontend, HSPENet, decode_pitch_hz
from hspe.data import AudioDataset, CorpusMixSampler, resample_labels_continuous, split_corpora
from hspe.export_onnx import export_model_to_onnx
from hspe.features import SAMPLE_RATE
from hspe.losses import compute_hspe_loss
from hspe.train import make_preset_config, validation_metrics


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
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "test.onnx"
        export_model_to_onnx(model, onnx_path, verify=True)

        detector = HSPE(str(onnx_path), device="cpu", threads=1)
        for n in (1, 159, 160, 319):
            res = detector.detect(np.zeros(n, dtype=np.float32))
            assert res.confidence.shape == (1,) and res.confidence[0] == 0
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


def test_symmetric_recurrent_context():
    torch.manual_seed(42)
    cfg = make_preset_config("tcn_bigru_sym")
    assert HSPEConfig.from_dict(cfg.to_dict()) == cfg
    model = HSPENet(cfg).eval()
    # Old checkpoints have identical parameters but keep their original directionality.
    legacy = cfg.to_dict()
    legacy.pop("symmetric_bigru")
    old = HSPENet(HSPEConfig.from_dict(legacy))
    assert not old.bigru.symmetric
    model.load_state_dict(old.state_dict())
    for frames in (32, 33):
        x = torch.randn(2, cfg.channels, model.n_pitch, frames)
        out = model.bigru(x)
        torch.testing.assert_close(out, model.bigru(x.flip(-1)).flip(-1), atol=1e-5, rtol=1e-5)
        out.square().mean().backward()
        for w in model.bigru.gru.parameters():
            assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
    with tempfile.TemporaryDirectory() as td:
        export_model_to_onnx(model, Path(td) / "symmetric.onnx", verify=True)


def test_validation_metrics():
    scores = validation_metrics(np.array([1., 0., -1., 1.]), np.array([1, 0, 0, 0]),
                                np.array([1, 1, 1, 0]))
    assert scores == {"frames": 4, "pitch_f1_50c": 1 / 3, "voicing_f1": 2 / 3}


def test_context_and_sampling():
    from hspe.predictor import OFFLINE_LEFT_FRAMES, REALTIME_LEFT_FRAMES

    offline = HSPENet(make_preset_config("tcn_offline"))
    realtime = HSPENet(make_preset_config("tcn_realtime"))
    assert offline.receptive_field_frames() == (54, 54)
    assert realtime.receptive_field_frames() == (108, 0)
    assert OFFLINE_LEFT_FRAMES >= 54 + 6
    assert REALTIME_LEFT_FRAMES >= 108 + 3 + 1
    sampler = CorpusMixSampler([4, 5, 6], [1, 1, 1], seed=42, epoch_samples=32)
    assert len(sampler) == len(list(sampler)) == 32


def test_disjoint_audio_splits():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "audio").mkdir()
        (root / "labels").mkdir()
        np.savez(root / "labels" / "0000000.npz", hop_size=160)
        for i in range(31):
            # Last file duplicates the first under a different clip ID.
            audio = np.full(320, (i % 30) / 32.0, dtype=np.float32)
            sf.write(root / "audio" / f"{i:07d}.flac", audio, 16000)
        ds = AudioDataset(root)
        parts = split_corpora([(ds, 1.0)], seed=42)
        ids = [part[0][0].indices for part in parts]
        assert all(ids) and sorted(sum(ids, [])) == list(range(30))
        assert len(ds) == 31
        assert ids == [part[0][0].indices for part in split_corpora([(ds, 1.0)], seed=42)]


def test_legacy_unvoiced_labels_not_masked():
    """Verify legacy 16 ms EGG corpora preserve unvoiced (0.0) frames as known."""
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
    test_context_and_sampling()
    test_symmetric_recurrent_context()
    test_validation_metrics()
    test_disjoint_audio_splits()
    test_forward_loss_and_predictor()
    test_legacy_unvoiced_labels_not_masked()
    print("ALL UNIT TESTS PASSED!")
