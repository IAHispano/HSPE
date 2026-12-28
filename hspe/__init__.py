"""HSPE (Harmonic-Spectral Pitch Estimation): fast, high-precision 100 Hz neural F0 and voicing estimator."""

from .predictor import (
    DEFAULT_HF_REPO,
    HSPE,
    HSPEPredictor,
    HSPEStream,
    PitchResult,
    resolve_model_path,
)

__version__ = "1.1.0"

__all__ = [
    "DEFAULT_HF_REPO",
    "HSPE",
    "HSPEConfig",
    "HSPEFrontend",
    "HSPENet",
    "HSPEPredictor",
    "HSPEStream",
    "PitchResult",
    "__version__",
    "decode_pitch_hz",
    "resolve_model_path",
]


def __getattr__(name: str):
    if name == "HSPEFrontend":
        from .features import HSPEFrontend

        return HSPEFrontend
    if name in ("HSPEConfig", "HSPENet", "decode_pitch_hz"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
