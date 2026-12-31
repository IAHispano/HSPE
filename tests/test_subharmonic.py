"""Regression coverage for v1.1 training and weight resolution."""
import unittest
from unittest.mock import patch

import torch

from hspe import resolve_model_path
from hspe.augment import _sample_pitch, apply_subharmonic_roughness
from hspe.data import ChunkDataset


class RoughnessTests(unittest.TestCase):
    def test_locked_sidebands_without_label_or_context_changes(self):
        # A constant 300 Hz carrier gives 150 and 100 Hz modulation respectively.
        t = torch.arange(16000, dtype=torch.float64) / 16000
        audio = torch.sin(2 * torch.pi * 300 * t).float().repeat(4, 1)
        source = torch.nn.functional.pad(audio, (320, 0), value=0.25)
        pitch = torch.full((4, 100), 300.)
        pitch[3] = float("nan")
        batch = dict(pitch_full=pitch, subharm_k=torch.tensor([2, 3, 2, 3]),
                     subharm_depth=torch.tensor([.2, .2, 0., .2]),
                     subharm_r2=torch.zeros(4), subharm_tone=torch.zeros(4),
                     subharm_phase=torch.zeros(4), subharm_start=torch.zeros(4),
                     subharm_end=torch.ones(4))
        original = source.clone()
        y = apply_subharmonic_roughness(source, batch, 320)
        torch.testing.assert_close(source, original)
        torch.testing.assert_close(y[:, :320], original[:, :320])
        torch.testing.assert_close(y[2:], original[2:])
        self.assertTrue(torch.isnan(pitch[3]).all())
        spectrum = torch.fft.rfft(y[:, 320:]).abs()
        for row, offset in enumerate((150, 100)):
            for sign in (-1, 1):
                ratio = spectrum[row, 300 + sign * offset] / spectrum[row, 300]
                self.assertAlmostEqual(ratio.item(), .1, delta=.01)
        self.assertIs(apply_subharmonic_roughness(source, {}, 320), source)

    def test_moving_pitch_matches_frame_timestamps(self):
        frames = torch.tensor([[110., 220., 165.], [440., 330., 220.]])
        for hop in (80, 160):
            samples = _sample_pitch(frames, 3 * hop, hop)
            torch.testing.assert_close(samples[:, ::hop], frames)
            torch.testing.assert_close(samples[:, hop // 2], frames[:, :2].mean(1))
            torch.testing.assert_close(samples[:, -1], frames[:, -1])

    def test_probability_bounds(self):
        for value in (-.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                ChunkDataset([], [], [], seed=42, subharm_prob=value)

    @patch("huggingface_hub.hf_hub_download")
    def test_pretrained_versions(self, download):
        for name in ("fast", "realtime", "hspe_fast.onnx"):
            resolve_model_path(name)
            self.assertEqual(download.call_args.kwargs["filename"], "v2.1.0/hspe_fast.onnx")
        resolve_model_path("offline")
        self.assertEqual(download.call_args.kwargs["filename"], "v2.1.0/hspe_offline.onnx")
        resolve_model_path("offline", repo_id="custom/models")
        self.assertEqual(download.call_args.kwargs["filename"], "hspe_offline.onnx")

    def test_validation_counts_include_misses_and_ignore_unknown(self):
        from scripts.validate_roughness import counts

        truth = torch.tensor([300., 300., 300., 300., 300., 0., float("nan")])
        pitch = torch.tensor([[300., 600., 100., 150., 300., 300., 300.]])
        logits = torch.tensor([[0., 1., 1., 1., -1., 1., 1.]])
        self.assertEqual(counts(pitch, logits, truth).tolist(), [[2, 10, 1, 2, 5]])

    def test_period_mix_and_voicing_gate(self):
        from types import SimpleNamespace
        from hspe.augment import draw_augmentation

        pools = [SimpleNamespace(kind="colored", point=False, label_safe=True)]
        for share, period in ((0., 2), (1., 3)):
            params = draw_augmentation(pools, [], 42, (0,), 1600, True, 1., share)
            self.assertEqual(params["subharm_k"], period)
            self.assertGreater(params["subharm_depth"], 0.)
            silent = draw_augmentation(pools, [], 42, (0,), 1600, False, 1., share)
            self.assertEqual(silent["subharm_depth"], 0.)
        with self.assertRaises(ValueError):
            ChunkDataset([], [], [], seed=42, period3_share=1.1)
