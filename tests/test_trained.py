"""Long-input release checks. Run against an installed wheel without PyTorch."""

import hashlib
import json
import os
import unittest
from pathlib import Path

import numpy as np

from hspe import HSPE, __version__, resolve_model_path


def release_models():
    """Verify both files before allowing the publisher to run the tests."""
    version = f"v{__version__}"
    release = Path(__file__).resolve().parents[1] / "paper" / version
    manifest = json.loads((release / "MANIFEST.json").read_text())
    for name in ("fast", "offline"):
        key = f"HSPE_TEST_{name.upper()}"
        path = Path(os.environ.get(key) or resolve_model_path(name))
        expected = manifest[f"hspe_{name}.onnx"]["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected {name} weights for {version}")
        os.environ[key] = str(path)


if __name__ == "__main__":
    release_models()


class TrainedModelTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("HSPE_TEST_FAST"), "Set HSPE_TEST_FAST to a trained Fast ONNX export")
    def test_fast_sustained_tones(self):
        detector = HSPE(os.environ["HSPE_TEST_FAST"], threads=1)
        t = np.arange(4 * 16000) / 16000
        for harmonics, minimum in ((1, .70), (4, .95), (8, .98)):
            hits = []
            for midi in range(36, 85, 2):
                hz = 440 * 2 ** ((midi - 69) / 12)
                phase = 2 * np.pi * hz * t
                x = sum(.25 * np.sin(i * phase) / i for i in range(1, harmonics + 1))
                result = detector.detect(x.astype("float32"))
                cents = 1200 * np.log2(np.maximum(1, result.pitch_hz) / hz)
                hits.append(np.mean((result.confidence >= .5) & (np.abs(cents) < 50)))
            self.assertGreater(float(np.mean(hits)), minimum, f"{harmonics} partials")

    @unittest.skipUnless(os.getenv("HSPE_TEST_FAST"), "Set HSPE_TEST_FAST to a trained Fast ONNX export")
    def test_trained_fast_long_stream(self):
        detector = HSPE(os.environ["HSPE_TEST_FAST"], threads=1)
        # Exercise a 60-second continuous voiced signal with +12 dB and -12 dB loudness steps
        # to catch late voicing collapse in both detect() and stream().
        rate = 16000
        t = np.arange(rate * 60 + 71, dtype=np.float64) / rate
        phase = np.cumsum(2 * np.pi * (220 + 70 * np.sin(t * 3)) / rate)
        x = (0.06 * np.sin(phase) + 0.03 * np.sin(2 * phase) + 0.015 * np.sin(3 * phase)).astype("float32")
        x[rate * 15 : rate * 45] *= 4.0  # +12 dB louder middle section, then -12 dB drop at 45s
        batch = detector.detect(x)
        for lo, hi in ((50, 1400), (1600, 4400), (4600, 5900)):
            self.assertGreater(float((batch.confidence[lo:hi] >= 0.5).mean()), 0.90)
        stream = detector.stream()
        parts = [stream.push(x[i:i+1379]) for i in range(0, len(x), 1379)]
        parts.append(stream.flush())
        s_conf = np.concatenate([p.confidence for p in parts])
        s_pitch = np.concatenate([p.pitch_hz for p in parts])
        self.assertEqual(len(s_conf), len(batch.confidence))
        for lo, hi in ((50, 1400), (1600, 4400), (4600, 5900)):
            self.assertGreater(float((s_conf[lo:hi] >= 0.5).mean()), 0.90)
        f_gt = 220 + 70 * np.sin((np.arange(len(s_pitch)) * 0.01) * 3)
        cents_late = np.abs(1200.0 * np.log2(np.maximum(s_pitch[4600:5900], 1.0) / f_gt[4600:5900]))
        self.assertLess(float(np.median(cents_late)), 15.0)
        if detector.bounded_horizon:
            self.assertTrue(detector.stateful)
            # Bounded-horizon exports must match single-pass batch inference in streaming mode.
            disagree = float(((s_conf >= 0.5) != (batch.confidence >= 0.5)).mean())
            self.assertLess(disagree, 0.005)

    @unittest.skipUnless(os.getenv("HSPE_TEST_OFFLINE"), "Set HSPE_TEST_OFFLINE to a trained Offline ONNX export")
    def test_trained_offline_long_loudness_step(self):
        detector = HSPE(os.environ["HSPE_TEST_OFFLINE"], threads=1)
        rate = 16000
        t = np.arange(rate * 60, dtype=np.float64) / rate
        phase = np.cumsum(2 * np.pi * (220 + 50 * np.sin(t * 2.5)) / rate)
        x = (0.04 * np.sin(phase) + 0.02 * np.sin(2 * phase) + 0.012 * np.sin(3 * phase)).astype("float32")
        x[rate * 15 : rate * 45] *= 6.0  # +15.6 dB middle section, then quiet ending
        res = detector.detect(x)
        for lo, hi in ((50, 1400), (1600, 4400), (4600, 5900)):
            self.assertGreater(float((res.confidence[lo:hi] >= 0.5).mean()), 0.90)


if __name__ == "__main__":
    unittest.main()
