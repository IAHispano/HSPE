"""Standalone ONNX pitch predictor and low-latency streaming interface for HSPE.

Native 100 Hz (hop=160 @ 16 kHz = 10 ms) fundamental frequency (F0) and calibrated
voicing-confidence estimation across 6 full octaves (32.7 Hz - 2134 Hz).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
HOP = 160
FRAME_PERIOD = HOP / SAMPLE_RATE  # 0.010 s = 100 Hz
FMIN = 32.70319566257483
FMAX = 2134.0
SILENCE_PEAK = 1e-5

DEFAULT_HF_REPO = "IAHispano/HSPE"
WEIGHTS_DIR = "v2.1.0"
MODEL_VARIANTS = {
    "offline": "hspe_offline.onnx",
    "fast": "hspe_fast.onnx",
    "hspe_offline": "hspe_offline.onnx",
    "hspe_fast": "hspe_fast.onnx",
    "hspe_offline.onnx": "hspe_offline.onnx",
    "hspe_fast.onnx": "hspe_fast.onnx",
    # Backwards-compatible aliases
    "realtime": "hspe_fast.onnx",
    "hspe_realtime": "hspe_fast.onnx",
    "hspe_realtime.onnx": "hspe_fast.onnx",
}


def resolve_model_path(
    model: str | os.PathLike = "offline",
    repo_id: str = DEFAULT_HF_REPO,
    cache_dir: Optional[str] = None,
) -> str:
    """Resolve a local ONNX path or auto-download a pretrained HSPE variant from Hugging Face."""
    raw = os.fspath(model)
    if os.path.isfile(raw):
        return raw
    key = raw.strip().lower()
    if key in MODEL_VARIANTS:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                f"Model variant {raw!r} requires `huggingface-hub` to auto-download from {repo_id}. "
                "Install it with `pip install huggingface-hub` or pass a local .onnx path."
            ) from exc
        # Preserve the original flat layout for third-party repositories.
        filename = MODEL_VARIANTS[key]
        if repo_id == DEFAULT_HF_REPO:
            filename = f"{WEIGHTS_DIR}/{filename}"
        return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
    raise FileNotFoundError(
        f"HSPE ONNX model not found: {raw!r}. Pass a valid .onnx path or one of: 'offline', 'fast'."
    )

# Keep inference windows near the training horizon (~2.0-2.5 s) with smooth
# overlap crossfading for legacy v2.0 graphs whose GRUs / clip-wide RMS can
# drift on multi-minute audio. Bounded-horizon v2.1+ exports run full 30 s
# single-pass windows at native speed with exact stateful streaming.
OFFLINE_LEFT_FRAMES = OFFLINE_RIGHT_FRAMES = 60
LOCAL_OFFLINE_PAD_FRAMES = 400
OFFLINE_WINDOW_FRAMES = 250
FAST_WINDOW_FRAMES = 200
BOUNDED_WINDOW_FRAMES = 3000
WINDOW_FADE_FRAMES = 25
REALTIME_LEFT_FRAMES = 108 + 3 + 1
REALTIME_RIGHT_FRAMES = 4


@dataclass
class PitchResult:
    """Native 100 Hz pitch estimation output."""

    timestamps: np.ndarray   # [T] seconds (10 ms native step)
    pitch_hz: np.ndarray     # [T] Hz (continuous F0 estimate)
    confidence: np.ndarray   # [T] calibrated correctness/voicing confidence in [0, 1]

    def voiced_pitch(self, threshold: float = 0.5) -> np.ndarray:
        """Return F0 in Hz where confidence >= threshold and 0.0 elsewhere."""
        return np.where(self.confidence >= threshold, self.pitch_hz, 0.0)


def _to_mono_float32(audio) -> np.ndarray:
    arr = np.asarray(audio)
    dtype = arr.dtype
    if arr.ndim == 2:
        arr = arr[:, 0] if arr.shape[1] == 1 else arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    if np.issubdtype(dtype, np.integer):
        full_scale = float(2 ** (np.iinfo(dtype).bits - 1))
        offset = 0.0 if np.issubdtype(dtype, np.signedinteger) else full_scale
        arr = (arr.astype(np.float32) - offset) / full_scale
    return np.ascontiguousarray(arr, dtype=np.float32)


class HSPEPredictor:
    """Self-contained ONNX pitch estimator returning native 100 Hz F0 and confidence.

    Supports both offline zero-lag models (`v2_clean_flagship`, `hspe_v2_offline`, `tcn_bigru`)
    and strictly causal low-latency streaming models (`hspe_v2_fast`, `tcn_fast`, 40 ms lookahead).
    """

    def __init__(
        self,
        model_path: str | os.PathLike = "offline",
        device: str = "cpu",
        threads: Optional[int] = None,
        spin: bool = False,
        repo_id: str = DEFAULT_HF_REPO,
        cache_dir: Optional[str] = None,
    ):
        resolved = resolve_model_path(model_path, repo_id=repo_id, cache_dir=cache_dir)
        self.model_path = resolved
        self.device = str(device).lower()

        opts = ort.SessionOptions()
        if threads is not None and threads > 0:
            opts.intra_op_num_threads = int(threads)
        if not spin:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        if "cuda" in self.device and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(self.model_path, opts, providers=providers)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.hop = int(meta.get("hop_size", HOP))
        self.sample_rate = int(meta.get("sample_rate", SAMPLE_RATE))
        self.model_fmin = float(meta.get("fmin", FMIN))
        self.model_fmax = float(meta.get("fmax", FMAX))
        self.windowed_offline = meta.get("windowed_offline", "").lower() == "true"
        self.causal = meta.get("causal", "False").lower() == "true"

        self.stream_left = int(meta.get("stream_left_frames", REALTIME_LEFT_FRAMES))
        self.bounded_horizon = meta.get("bounded_horizon", "False").lower() == "true"
        self.local_offline_rms = meta.get("local_offline_rms", "False").lower() == "true"
        has_state_io = self.causal and any(
            x.name == "history" for x in self.session.get_overridable_initializers()
        )
        # Legacy V2.0 Fast exports (stream_left_frames == 151, bounded_horizon == False)
        # use bounded rolling audio context rather than unbounded GRU history carry to
        # prevent long-stream drift. Bounded-horizon v2.1+ exports use exact stateful carry.
        self.stateful = has_state_io and (self.bounded_horizon or self.stream_left < 120)

    def _run_chunk(self, audio: np.ndarray, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
        pitch, conf, _ = self._infer(audio, fmin, fmax)
        return pitch, conf

    def _infer(self, audio, fmin, fmax, *, history=None, save_state=False):
        # Offline phase differences need two frames even for sub-hop inputs.
        frames = max(1, len(audio) // self.hop)
        if len(audio) < 2 * self.hop:
            audio = np.pad(audio, (0, 2 * self.hop - len(audio)))
        inputs = {
            "audio": audio[None, :],
            "fmin": np.asarray(fmin, dtype=np.float32),
            "fmax": np.asarray(fmax, dtype=np.float32),
        }
        if history is not None:
            inputs["history"] = history
        names = ["pitch", "confidence"]
        if save_state and self.stateful:
            names.append("states")
        pitch, conf, *states = self.session.run(names, inputs)
        pitch = np.asarray(pitch[0, :frames], dtype=np.float64)
        conf = np.asarray(conf[0, :frames], dtype=np.float64)
        n = len(conf)
        if n > 0 and len(audio) >= n * self.hop:
            hops = audio[: n * self.hop].reshape(n, self.hop)
            conf[np.abs(hops).max(axis=1) < SILENCE_PEAK] = 0.0
        return pitch, conf, states[0] if states else None

    def detect(
        self,
        audio,
        sample_rate: int = SAMPLE_RATE,
        fmin: Optional[float] = None,
        fmax: Optional[float] = None,
    ) -> PitchResult:
        """Estimate continuous F0 (Hz) and calibrated confidence on the native 10 ms grid."""
        sig = _to_mono_float32(audio)
        if sig.size == 0:
            z = np.zeros(0, dtype=np.float64)
            return PitchResult(z, z, z)

        if sample_rate != self.sample_rate:
            try:
                import soxr

                sig = soxr.resample(sig, sample_rate, self.sample_rate).astype(np.float32)
            except ImportError:
                import librosa

                sig = librosa.resample(sig, orig_sr=sample_rate, target_sr=self.sample_rate).astype(np.float32)

        lo = max(self.model_fmin, float(fmin)) if fmin is not None else self.model_fmin
        hi = min(self.model_fmax, float(fmax)) if fmax is not None else self.model_fmax
        if hi <= lo:
            lo, hi = self.model_fmin, self.model_fmax

        n = max(1, len(sig) // self.hop)
        if self.bounded_horizon:
            win_frames = BOUNDED_WINDOW_FRAMES
        else:
            win_frames = FAST_WINDOW_FRAMES if self.causal else OFFLINE_WINDOW_FRAMES
        if self.windowed_offline or n <= win_frames:
            pitch, conf = self._run_chunk(sig, lo, hi)
        elif self.bounded_horizon and self.stateful:
            pitch = np.empty(n, dtype=np.float64)
            conf = np.empty(n, dtype=np.float64)
            history = None
            for start in range(0, n, win_frames):
                end = min(start + win_frames, n)
                left = max(0, start - self.stream_left)
                right = (end + REALTIME_RIGHT_FRAMES) * self.hop if end < n else len(sig)
                pw, cw, states = self._infer(
                    sig[left * self.hop : right], lo, hi, history=history, save_state=end < n
                )
                pitch[start:end] = pw[start - left : end - left]
                conf[start:end] = cw[start - left : end - left]
                if states is not None:
                    # Keep only committed states aligned with the next window's left context.
                    history = states[:, max(0, end - self.stream_left) - left : end - left].copy()
        else:
            if self.causal:
                left_pad = self.stream_left
                right_pad = REALTIME_RIGHT_FRAMES
            elif self.local_offline_rms:
                left_pad = LOCAL_OFFLINE_PAD_FRAMES
                right_pad = LOCAL_OFFLINE_PAD_FRAMES
            else:
                left_pad = OFFLINE_LEFT_FRAMES
                right_pad = OFFLINE_RIGHT_FRAMES
            fade = min(WINDOW_FADE_FRAMES, win_frames // 2)
            step = win_frames - fade
            pitch = np.zeros(n, dtype=np.float64)
            conf = np.zeros(n, dtype=np.float64)
            w_acc = np.zeros(n, dtype=np.float64)
            pos = 0
            while pos < n:
                end = min(pos + win_frames, n)
                l = max(0, pos - left_pad)
                r = min(len(sig), (end + right_pad) * self.hop) if end < n else len(sig)
                pw, cw, _ = self._infer(sig[l * self.hop : r], lo, hi)
                ps = pw[pos - l : end - l]
                cs = cw[pos - l : end - l]
                m = len(ps)
                w = np.ones(m, dtype=np.float64)
                if pos > 0 and fade > 0:
                    k = min(fade, m)
                    w[:k] = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
                if end < n and fade > 0:
                    k = min(fade, m)
                    w[m - k :] = np.minimum(w[m - k :], np.linspace(1.0 - 0.5 / k, 0.5 / k, k))
                sl = slice(pos, end)
                prev_w = w_acc[sl]
                has_prev = prev_w > 0
                tot_w = prev_w + w
                agree = has_prev & (
                    np.abs(np.log(np.maximum(ps, 1.0) / np.maximum(pitch[sl], 1.0))) < 0.12
                )
                p_dom = np.where(~has_prev | (w >= prev_w), ps, pitch[sl])
                p_blend = np.exp(
                    (
                        prev_w * np.log(np.maximum(pitch[sl], 1.0))
                        + w * np.log(np.maximum(ps, 1.0))
                    )
                    / np.maximum(tot_w, 1e-12)
                )
                pitch[sl] = np.where(agree, p_blend, p_dom)
                conf[sl] = (prev_w * conf[sl] + w * cs) / np.maximum(tot_w, 1e-12)
                w_acc[sl] = tot_w
                if end == n:
                    break
                pos += step

        timestamps = np.arange(len(pitch), dtype=np.float64) * (self.hop / float(self.sample_rate))
        return PitchResult(timestamps=timestamps, pitch_hz=pitch, confidence=conf)

    def predict(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        fmin: float = 50.0,
        fmax: float = 2000.0,
        threshold: float = 0.5,
        hop_size: int = HOP,
        n_frames: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return voicing-masked (f0_hz, confidence) as float32 at 100 Hz or a custom hop_size."""
        res = self.detect(audio, sample_rate=sample_rate, fmin=fmin, fmax=fmax)
        if hop_size == self.hop and sample_rate == self.sample_rate:
            f0 = np.where(res.confidence >= threshold, res.pitch_hz, 0.0).astype(np.float32)
            conf = res.confidence.astype(np.float32)
            if n_frames is not None:
                if len(f0) < n_frames:
                    f0 = np.pad(f0, (0, n_frames - len(f0)))
                    conf = np.pad(conf, (0, n_frames - len(conf)))
                else:
                    f0 = f0[:n_frames]
                    conf = conf[:n_frames]
            return f0, conf

        if n_frames is None:
            n_frames = max(
                1,
                int(round(len(res.timestamps) * (self.hop / self.sample_rate) / (hop_size / float(sample_rate)))),
            )
        target_t = np.arange(n_frames, dtype=np.float64) * (hop_size / float(sample_rate))
        conf_i = np.interp(target_t, res.timestamps, res.confidence, left=0.0, right=0.0).astype(np.float32)
        voiced = (res.confidence >= threshold) & (res.pitch_hz > 0)
        if np.any(voiced):
            f0_i = np.exp2(np.interp(target_t, res.timestamps[voiced], np.log2(res.pitch_hz[voiced]))).astype(
                np.float32
            )
            f0_i[conf_i < threshold] = 0.0
            return f0_i, conf_i
        return np.zeros(n_frames, dtype=np.float32), conf_i

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "offline",
        repo_id: str = DEFAULT_HF_REPO,
        device: str = "cpu",
        threads: Optional[int] = None,
        spin: bool = False,
        cache_dir: Optional[str] = None,
    ) -> "HSPEPredictor":
        """Load a pretrained HSPE ONNX model ('offline' or 'fast') from Hugging Face."""
        return cls(
            model_path=variant,
            device=device,
            threads=threads,
            spin=spin,
            repo_id=repo_id,
            cache_dir=cache_dir,
        )

    def stream(self, fmin: Optional[float] = None, fmax: Optional[float] = None) -> "HSPEStream":
        """Create a stateful streaming pitch tracker (40 ms bounded lookahead in causal mode)."""
        return HSPEStream(self, fmin=fmin, fmax=fmax)


class HSPEStream:
    """Stateful chunked streaming pitch tracker with exact bounded lookahead.

    Stateful Fast exports retain the GRU output for committed context frames.
    Legacy graphs without state I/O restart recurrence after each history trim.
    In causal mode (`tcn_realtime`): lookahead = 40 ms (4 frames @ 10 ms).
    In offline mode (`tcn_offline`): lookahead = 600 ms (60 frames @ 10 ms).
    """

    def __init__(
        self,
        predictor: HSPEPredictor,
        fmin: Optional[float] = None,
        fmax: Optional[float] = None,
    ):
        self.predictor = predictor
        self.fmin = max(predictor.model_fmin, float(fmin)) if fmin is not None else predictor.model_fmin
        self.fmax = min(predictor.model_fmax, float(fmax)) if fmax is not None else predictor.model_fmax
        if self.fmax <= self.fmin:
            self.fmin, self.fmax = predictor.model_fmin, predictor.model_fmax
        self.hop = predictor.hop
        self.sr = predictor.sample_rate
        offline_pad = LOCAL_OFFLINE_PAD_FRAMES if predictor.local_offline_rms else OFFLINE_LEFT_FRAMES
        self.left_frames = predictor.stream_left if predictor.causal else offline_pad
        self.lookahead_frames = REALTIME_RIGHT_FRAMES if predictor.causal else offline_pad

        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start_frame = 0
        self._emitted_frames = 0
        self._history = None
        self._input_rate = None
        self._resampler = None

    def push(self, chunk: np.ndarray, sample_rate: int = SAMPLE_RATE) -> PitchResult:
        sig = _to_mono_float32(chunk)
        if sig.size:
            if self._input_rate is not None and sample_rate != self._input_rate:
                raise ValueError("Flush the stream before changing the sample rate")
            if sample_rate != self.sr:
                import soxr

                if self._resampler is None:
                    self._resampler = soxr.ResampleStream(sample_rate, self.sr, 1, dtype="float32")
                sig = self._resampler.resample_chunk(sig)
            self._input_rate = sample_rate
        if sig.size == 0:
            z = np.zeros(0, dtype=np.float64)
            return PitchResult(z, z, z)

        self._buf = np.concatenate([self._buf, sig])
        total_avail = self._buf_start_frame + len(self._buf) // self.hop
        final_end = total_avail - self.lookahead_frames
        if final_end <= self._emitted_frames:
            z = np.zeros(0, dtype=np.float64)
            return PitchResult(z, z, z)

        pitch, conf, states = self.predictor._infer(
            self._buf, self.fmin, self.fmax, history=self._history, save_state=True
        )
        rel_start = self._emitted_frames - self._buf_start_frame
        rel_end = final_end - self._buf_start_frame
        p_out = pitch[rel_start:rel_end]
        c_out = conf[rel_start:rel_end]
        t_out = np.arange(self._emitted_frames, final_end, dtype=np.float64) * (self.hop / float(self.sr))
        self._emitted_frames = final_end

        # Trim history beyond left_frames
        keep_from_frame = max(self._buf_start_frame, self._emitted_frames - self.left_frames)
        drop_frames = keep_from_frame - self._buf_start_frame
        if states is not None:
            # Never commit the lookahead tail. Its features still depend on future audio.
            self._history = states[:, drop_frames:rel_end].copy()
        if drop_frames > 0:
            self._buf = self._buf[drop_frames * self.hop :]
            self._buf_start_frame = keep_from_frame

        return PitchResult(timestamps=t_out, pitch_hz=p_out, confidence=c_out)

    def flush(self) -> PitchResult:
        """Emit the remaining audio and reset all per-stream state for reuse."""
        if self._resampler is not None:
            tail = self._resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
            self._buf = np.concatenate((self._buf, tail))
        start = self._emitted_frames - self._buf_start_frame
        if self._buf.size and (not self._emitted_frames or len(self._buf) // self.hop > start):
            pitch, conf, _ = self.predictor._infer(
                self._buf, self.fmin, self.fmax, history=self._history
            )
            p_out, c_out = pitch[start:], conf[start:]
        else:
            p_out = c_out = np.empty(0, dtype=np.float64)
        times = (self._emitted_frames + np.arange(len(p_out))) * (self.hop / self.sr)
        self._buf = np.empty(0, dtype=np.float32)
        self._buf_start_frame = self._emitted_frames = 0
        self._history = self._resampler = self._input_rate = None
        return PitchResult(times, p_out, c_out)


# Primary standalone alias
HSPE = HSPEPredictor
