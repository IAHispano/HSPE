"""Numerical and integration checks for the optional v2 training path."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from hspe.model import HSPENet
from hspe.train import augment_batch, make_preset_config
from hspe.v2 import distill_loss, interval_loss, load_source


class PairedTraining(unittest.TestCase):
    def test_paired_crop_after_resampling_and_before_degradation(self):
        # A peak-level change is enough to tell the two paths apart.
        audio = torch.linspace(-0.2, 0.2, 800).unsqueeze(0)
        batch = {
            "audio": audio.clone(),
            "pitch": torch.tensor([[float("nan"), 110.0, 110.0, 0.0]]),
            "stage_on": torch.tensor([[0, 0, 0, 1]]),
            "level_dbfs": torch.tensor([-12.0]),
            "codec": torch.zeros(1, dtype=torch.long),
        }
        device = torch.device("cpu")
        single = augment_batch(batch, 160, 160, device)
        pair = augment_batch(batch, 160, 160, device, paired=True)
        self.assertNotIn("clean", single)
        torch.testing.assert_close(pair["clean"], audio[:, 160:])
        torch.testing.assert_close(pair["audio"], single["audio"], atol=0, rtol=0)
        torch.testing.assert_close(pair["pitch"], single["pitch"], equal_nan=True)
        self.assertFalse(torch.allclose(pair["clean"], pair["audio"]))
        self.assertEqual(pair["audio"].size(1), pair["pitch"].size(1) * 160)

    def test_independent_pitch_and_voicing_masks(self):
        centers = torch.tensor([100.0, 200.0, 400.0]).log()
        clean = torch.tensor([[[0.0, 20.0, 0.0]] * 5], requires_grad=True)
        voice = torch.tensor([[3.0, 3.0, -3.0, 3.0, -3.0]], requires_grad=True)
        target = torch.tensor([[200.0, 100.0, 0.0, float("nan"), 200.0]])
        student = torch.zeros_like(clean, requires_grad=True)
        student_v = torch.zeros_like(voice, requires_grad=True)
        loss, stats = distill_loss(student, student_v, clean, voice, target, centers)
        loss.backward()
        self.assertIsNone(clean.grad)
        self.assertIsNone(voice.grad)
        self.assertAlmostEqual(stats["teacher_pitch_coverage"].item(), 2 / 3)
        self.assertAlmostEqual(stats["teacher_voice_coverage"].item(), 3 / 4)
        self.assertEqual(
            (student.grad.abs().sum(-1) > 0).tolist(),
            [[True, False, False, False, True]],
        )
        self.assertEqual(
            (student_v.grad != 0).tolist(), [[True, True, True, False, False]]
        )

    def test_unknown_frames_and_no_intervals(self):
        for length in (1, 16):
            p = torch.randn(1, length, 5, requires_grad=True)
            v = torch.randn(1, length, requires_grad=True)
            y = torch.full_like(v, float("nan"))
            loss, stats = distill_loss(
                p, v, p.detach() + 1, -v.detach(), y, torch.arange(5.0)
            )
            total = loss + interval_loss(p, y, 36)
            self.assertEqual(total.item(), 0)
            self.assertTrue(all(x.item() == 0 for x in stats.values()))
            total.backward()
            self.assertEqual(p.grad.abs().sum().item(), 0)
            self.assertEqual(v.grad.abs().sum().item(), 0)

    def test_teacher_checks_and_initialization(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            splits = {
                "train": {"x": [1]},
                "validation": {"x": [2]},
                "calibration": {"x": [3]},
            }
            (root / "splits.json").write_text(json.dumps(splits))
            (root / "epochs").mkdir()
            path = root / "epochs" / "raw_0001.pt"
            cfg = make_preset_config("tcn_offline")
            src = HSPENet(cfg)
            ckpt = {"config": cfg.to_dict(), "state_dict": src.state_dict()}
            torch.save(ckpt, path)
            state = torch.get_rng_state()
            live = make_preset_config("tcn_realtime")
            net, digest = load_source(path, splits, live, teacher=True)
            self.assertFalse(
                net.training or any(p.requires_grad for p in net.parameters())
            )
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            initial, init_hash = load_source(path, splits, cfg, teacher=False)
            self.assertEqual(init_hash, digest)
            torch.testing.assert_close(src.state_dict(), initial.state_dict())
            with self.assertRaisesRegex(ValueError, "splits"):
                load_source(path, {}, cfg, teacher=True)
            cross_bpo_net, _ = load_source(
                path, splits, make_preset_config("tcn_realtime_v2"), teacher=True
            )
            self.assertEqual(cross_bpo_net.cfg.bpo, cfg.bpo)
            bad_hop = make_preset_config("tcn_offline")
            bad_hop.hop_size = 320
            with self.assertRaisesRegex(ValueError, "hop_size"):
                load_source(path, splits, bad_hop, teacher=True)
            with self.assertRaisesRegex(ValueError, "same preset"):
                load_source(path, splits, live, teacher=False)
            torch.save({**ckpt, "calibration": {}}, path)
            with self.assertRaisesRegex(ValueError, "raw weights"):
                load_source(path, splits, cfg, teacher=False)


class IntervalTraining(unittest.TestCase):
    def test_fractional_signed_likelihood_against_joint_table(self):
        p = torch.tensor([[[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]]])
        logits = p.log().requires_grad_()
        joint = p[0, 0, :, None] * p[0, 1, None, :]
        for d in (-2.0, -1.25, 0.0, 0.5, 2.0):
            y = torch.tensor([[100.0, 100.0 * 2 ** (d / 12)]])
            lo = math.floor(d)
            hi = math.ceil(d)
            w = d - lo
            expected = (
                -(1 - w) * joint.diag(lo).sum().log() - w * joint.diag(hi).sum().log()
            )
            actual = interval_loss(logits, y, 12)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            reverse = interval_loss(logits.flip(1), y.flip(1), 12)
            torch.testing.assert_close(actual, reverse)
            actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_gaps_break_long_intervals(self):
        y = torch.tensor(
            [[100.0, 0.0, 100.0, 200.0], [100.0, 100.0, float("nan"), 200.0]]
        )
        logits = torch.randn(2, 4, 8, requires_grad=True)
        loss = interval_loss(logits, y, 3, lags=(3,))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(logits.grad.abs().sum().item(), 0)

    def test_real_jump_beats_flat_prediction(self):
        logits = torch.tensor(
            [[[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 8.0]]], requires_grad=True
        )
        correct = interval_loss(logits, torch.tensor([[110.0, 220.0]]), 3)
        mistake = interval_loss(logits, torch.tensor([[110.0, 110.0]]), 3)
        self.assertLess(correct.item(), mistake.item())
        mistake.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
