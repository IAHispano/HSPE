"""Tests for standalone HSPE interfaces: CLI, fixed singer-disjoint splits, and causal streaming parity."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from hspe import HSPE, HSPENet
from hspe.cli import main as cli_main
from hspe.data import load_fixed_splits
from hspe.export_onnx import export_model_to_onnx
from hspe.losses import distill_loss
from hspe.train import make_preset_config


class ReleaseInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

        torch.manual_seed(0)
        offline_model = HSPENet(make_preset_config("tcn_offline")).eval()
        cls.offline_onnx = cls.root / "offline.onnx"
        export_model_to_onnx(offline_model, cls.offline_onnx, verify=True)

        realtime_model = HSPENet(make_preset_config("tcn_fast")).eval()
        cls.realtime_onnx = cls.root / "fast.onnx"
        export_model_to_onnx(realtime_model, cls.realtime_onnx, verify=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cli_outputs(self):
        t = np.arange(8000, dtype=np.float32) / 16000.0
        tone = (0.3 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)
        wav = self.root / "sample.wav"
        sf.write(wav, tone, 16000)

        for ext in (".csv", ".npy", ".npz", ".json"):
            out = self.root / f"pitch{ext}"
            rc = cli_main([str(wav), "--model", str(self.offline_onnx), "--out", str(out), "--threads", "1"])
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())

        with (self.root / "pitch.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 50)
        arr = np.load(self.root / "pitch.npy")
        self.assertEqual(arr.shape, (50,))
        data = np.load(self.root / "pitch.npz")
        self.assertEqual(data["pitch_hz"].shape, (50,))
        payload = json.loads((self.root / "pitch.json").read_text())
        self.assertEqual(payload["frames"], 50)

    def test_causal_streaming_matches_batch_across_irregular_chunks(self):
        rng = np.random.default_rng(7)
        audio = (0.25 * rng.standard_normal(16000 * 2)).astype(np.float32)
        detector = HSPE(str(self.realtime_onnx), device="cpu", threads=1)
        batch = detector.detect(audio, sample_rate=16000, fmin=50.0, fmax=2000.0)

        stream = detector.stream(fmin=50.0, fmax=2000.0)
        chunks = [320, 457, 160, 1280, 913, 1600]
        pos = 0
        p_parts, c_parts, t_parts = [], [], []
        idx = 0
        while pos < len(audio):
            step = chunks[idx % len(chunks)]
            res = stream.push(audio[pos : pos + step], sample_rate=16000)
            if len(res.pitch_hz):
                p_parts.append(res.pitch_hz)
                c_parts.append(res.confidence)
                t_parts.append(res.timestamps)
            pos += step
            idx += 1
        tail = stream.flush()
        if len(tail.pitch_hz):
            p_parts.append(tail.pitch_hz)
            c_parts.append(tail.confidence)
            t_parts.append(tail.timestamps)

        p_stream = np.concatenate(p_parts)
        c_stream = np.concatenate(c_parts)
        t_stream = np.concatenate(t_parts)
        np.testing.assert_allclose(t_stream, batch.timestamps, atol=1e-12)
        np.testing.assert_allclose(p_stream, batch.pitch_hz, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(c_stream, batch.confidence, atol=1e-5)

    def test_stateful_fast_resampling_and_reset(self):
        detector = HSPE(self.realtime_onnx, threads=1)
        self.assertTrue(detector.stateful)
        stream = detector.stream()
        for rate in (44100, 48000, 16000):
            x = np.random.default_rng(rate).normal(0, .1, rate * 2 + 97).astype("float32")
            parts = [stream.push(x[i:i+1001], rate) for i in range(0, len(x), 1001)]
            self.assertLess(len(stream._buf), (stream.left_frames + 5) * 160)
            self.assertEqual(stream._history.shape[1], stream.left_frames)
            parts.append(stream.flush())
            self.assertEqual(len(stream.flush().pitch_hz), 0)
            batch = detector.detect(x, rate)
            for attr in ("timestamps", "pitch_hz", "confidence"):
                values = np.concatenate([getattr(part, attr) for part in parts])
                np.testing.assert_allclose(values, getattr(batch, attr), rtol=1e-5, atol=1e-5)
        stream.push(np.zeros(50, np.float32))
        self.assertEqual(len(stream.flush().timestamps), 1)

    @unittest.skipUnless(os.getenv("HSPE_TEST_FAST"), "Set HSPE_TEST_FAST to a trained Fast ONNX export")
    def test_trained_fast_long_stream(self):
        detector = HSPE(os.environ["HSPE_TEST_FAST"], threads=1)
        # Exercise a 32-second continuous voiced signal with a +12 dB loudness jump
        # to guarantee zero long-sequence GRU saturation collapse in both detect() and stream().
        rate = 16000
        t = np.arange(rate * 32 + 71, dtype=np.float64) / rate
        phase = np.cumsum(2 * np.pi * (220 + 70 * np.sin(t * 3)) / rate)
        x = (0.08 * np.sin(phase) + 0.04 * np.sin(2 * phase) + 0.02 * np.sin(3 * phase)).astype("float32")
        x[rate * 16 :] *= 4.0  # +12 dB loudness step halfway through
        batch = detector.detect(x)
        # Voicing must remain high in both quiet first half and loud second half
        self.assertGreater(float((batch.confidence[50:1500] >= 0.5).mean()), 0.90)
        self.assertGreater(float((batch.confidence[1700:3100] >= 0.5).mean()), 0.90)
        stream = detector.stream()
        parts = [stream.push(x[i:i+1379]) for i in range(0, len(x), 1379)]
        parts.append(stream.flush())
        s_conf = np.concatenate([p.confidence for p in parts])
        s_pitch = np.concatenate([p.pitch_hz for p in parts])
        self.assertEqual(len(s_conf), len(batch.confidence))
        self.assertGreater(float((s_conf[50:1500] >= 0.5).mean()), 0.90)
        self.assertGreater(float((s_conf[1700:3100] >= 0.5).mean()), 0.90)
        # Pitch tracking must stay accurate at the end of a 32s stream
        f_gt = 220 + 70 * np.sin((np.arange(len(s_pitch)) * 0.01) * 3)
        cents_late = np.abs(1200.0 * np.log2(np.maximum(s_pitch[2000:3100], 1.0) / f_gt[2000:3100]))
        self.assertLess(float(np.median(cents_late)), 15.0)

    @unittest.skipUnless(os.getenv("HSPE_TEST_OFFLINE"), "Set HSPE_TEST_OFFLINE to a trained Offline ONNX export")
    def test_trained_offline_long_loudness_step(self):
        detector = HSPE(os.environ["HSPE_TEST_OFFLINE"], threads=1)
        rate = 16000
        t = np.arange(rate * 32, dtype=np.float64) / rate
        phase = np.cumsum(2 * np.pi * (220 + 50 * np.sin(t * 2.5)) / rate)
        x = (0.05 * np.sin(phase) + 0.025 * np.sin(2 * phase) + 0.015 * np.sin(3 * phase)).astype("float32")
        x[rate * 16 :] *= 6.0  # +15.6 dB louder second half (mimics quiet intro + loud chorus)
        res = detector.detect(x)
        self.assertGreater(float((res.confidence[50:1500] >= 0.5).mean()), 0.90)
        self.assertGreater(float((res.confidence[1700:3100] >= 0.5).mean()), 0.90)

    def test_fixed_split_loader_and_leak_detection(self):
        split_file = Path("runs/finals/split.json")
        if split_file.is_file() and Path("dataset/train/PTDB/audio").is_dir():
            tr, cal, val = load_fixed_splits("dataset/train", split_file, preset="full")
            self.assertEqual(sum(len(ds) for ds, _ in tr), 28095)
            self.assertEqual(sum(len(ds) for ds, _ in cal), 1051)
            self.assertEqual(sum(len(ds) for ds, _ in val), 1068)

            bad = json.loads(split_file.read_text())
            bad["validation"]["PTDB"].append(bad["train"]["PTDB"][0])
            bad_path = self.root / "bad_split.json"
            bad_path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "leaks clip IDs"):
                load_fixed_splits("dataset/train", bad_path, preset="full")

    def test_v2_exports_gain_invariance_and_streaming_metadata(self):
        torch.manual_seed(1)
        v2_off = HSPENet(make_preset_config("v2_clean_flagship")).eval()
        v2_off_onnx = self.root / "v2_off.onnx"
        export_model_to_onnx(v2_off, v2_off_onnx, verify=True)

        v2_fast = HSPENet(make_preset_config("hspe_v2_fast")).eval()
        v2_fast_onnx = self.root / "v2_fast.onnx"
        export_model_to_onnx(v2_fast, v2_fast_onnx, verify=True)

        det_off = HSPE(v2_off_onnx, threads=1)
        det_fast = HSPE(v2_fast_onnx, threads=1)
        self.assertFalse(det_off.causal)
        self.assertTrue(det_fast.causal)
        self.assertEqual(det_fast.stream_left, 151)

        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        sig = sum((0.25 / h) * np.sin(2 * np.pi * 220.0 * h * t) for h in range(1, 6)).astype(np.float32)
        for det in (det_off, det_fast):
            r0 = det.detect(sig, sr)
            r1 = det.detect(sig * 0.01, sr)  # -40 dB
            cents = np.abs(1200.0 * np.log2(np.maximum(r1.pitch_hz, 1e-6) / np.maximum(r0.pitch_hz, 1e-6)))
            self.assertLess(float(cents.max()), 0.1)
            self.assertLess(float(np.abs(r1.confidence - r0.confidence).max()), 2e-3)

    def test_cross_resolution_distillation(self):
        teacher = HSPENet(make_preset_config("tcn_bigru")).eval()
        student = HSPENet(make_preset_config("tcn_fast")).train()
        x = torch.randn(1, 8000) * 0.1
        with torch.no_grad():
            tp, _, tv = teacher(x)
        sp, _, sv = student(x)
        target = torch.full((1, sp.shape[1]), 220.0)
        target[:, :5] = 0.0
        target[:, 5:7] = float("nan")
        loss, stats = distill_loss(
            sp, sv, tp, tv, target, student.log_pitch_centers,
            teacher.cfg.decode_window, teacher_log_centers=teacher.log_pitch_centers,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIn("teacher_kl", stats)


if __name__ == "__main__":
    unittest.main()
