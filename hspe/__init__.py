"""HSPE (Harmonic-Spectral Pitch Estimation): fast, high-precision 100 Hz neural F0 and voicing estimator."""

from .features import HSPEFrontend
from .model import HSPEConfig, HSPENet, decode_pitch_hz
from .predictor import HSPE, HSPEPredictor, HSPEStream, PitchResult

__all__ = [
    "HSPE",
    "HSPEConfig",
    "HSPEFrontend",
    "HSPENet",
    "HSPEPredictor",
    "HSPEStream",
    "PitchResult",
    "decode_pitch_hz",
]
