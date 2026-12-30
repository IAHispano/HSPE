"""GPU-accelerated full 2^3 acoustic degradation pipeline for pitch training.

Key design features:
  1. Complete 2^3 factor coverage across standalone `room`, `scene`, `mic`, pairwise combinations,
     and full `scene+room+mic` with level variation.
  2. Wide SIR range [-6, 18] dB spanning low-, mid-, and high-SNR noise conditions.
  3. Vocal & broadcast stressors: missing-fundamental HPF (up to 420 Hz), soft preamp saturation,
     and MP3 codec degradation (auto-detected libsndfile support).
  4. Native 10 ms (hop=160) voiced-power alignment.
"""

from __future__ import annotations

import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from .features import DEFAULT_HOP_SIZE, SAMPLE_RATE

STAGE_ORDER = ("scene", "room", "mic", "level")
(
    SALT_PATTERN,
    SALT_SCENE,
    SALT_ROOM,
    SALT_MIC,
    SALT_LEVEL,
    SALT_CODEC,
    SALT_CHUNK,
    SALT_NOISE,
    SALT_PERM,
    SALT_SHUFFLE,
    SALT_BN_RECAL,
    SALT_CALIB,
    SALT_PSHIFT,
    SALT_SUBHARM,
) = range(14)

# Full factorial + clean coverage with extra weight on hard reverb & scene+room conditions!
PATTERNS = (
    ("identity", ()),
    ("level", ("level",)),
    ("scene", ("scene", "level")),
    ("room", ("room", "level")),
    ("mic", ("mic", "level")),
    ("scene_room", ("scene", "room", "level")),
    ("scene_mic", ("scene", "mic", "level")),
    ("room_mic", ("room", "mic", "level")),
    ("full", ("scene", "room", "mic", "level")),
)
PATTERN_PROBS = np.array([0.08, 0.06, 0.14, 0.14, 0.08, 0.16, 0.10, 0.08, 0.16], dtype=np.float64)
PATTERN_PROBS /= PATTERN_PROBS.sum()
PATTERN_STAGES = {name: frozenset(st) for name, st in PATTERNS}
PATTERN_NAMES = tuple(name for name, _ in PATTERNS)

SRC_EMPTY, SRC_COLORED, SRC_POOL = 0, 1, 2
SOURCE_SLOTS = 2
NOISE_ALPHA_RANGE = (0.0, 1.2)
NOISE_FMIN_HZ = 20.0
SIR_DB_RANGE = (-6.0, 18.0)
VOICELESS_RMS_DBFS_RANGE = (-40.0, -10.0)
LEVEL_PEAK_DBFS_RANGE = (-38.0, -3.0)
F_LO_CHOICES = (20.0, 80.0, 220.0, 340.0, 420.0)
F_LO_PROBS = np.array([0.35, 0.25, 0.20, 0.12, 0.08], dtype=np.float64)
F_HI_HZ_LOG_RANGE = (2200.0, 8000.0)
MIC_HALF_ORDER_CHOICES = (2, 4, 8)
BRICKWALL_PROB = 0.45
BRICKWALL_EDGE_HZ = 40.0
MP3_PROB = 0.35
SAT_PROB = 0.18

ACTIVE_WIN_S, ACTIVE_HOP_S, ACTIVE_CUT_DB = 0.100, 0.050, 25.0
NORM_FREQ_MIN, NORM_FREQ_MAX = 1e-4, 0.999
CORNER_GAP = 1e-4
TAN_ARG_MIN, TAN_ARG_MARGIN = 1e-7, 1e-4
POWER_FLOOR = 1e-12
RMS_FLOOR = 1e-9
PEAK_DIVIDE_FLOOR = 1e-30
REFLECT_PAD = 4096
CODEC_THREADS = 4
CODEC_LEAD_S = 0.5
VOICED_THRESHOLD = 0.5

_codec_pool = None
_mp3_supported = None


def _check_mp3_support() -> bool:
    global _mp3_supported
    if _mp3_supported is not None:
        return _mp3_supported
    try:
        buf = io.BytesIO()
        x = np.zeros(SAMPLE_RATE, dtype=np.float32)
        with sf.SoundFile(buf, "w", samplerate=SAMPLE_RATE, channels=1, format="MP3", subtype="MPEG_LAYER_III") as fh:
            fh.write(x)
        buf.seek(0)
        z, _ = sf.read(buf, dtype="float32")
        _mp3_supported = len(z) == len(x)
    except Exception:
        _mp3_supported = False
    return _mp3_supported


def item_seed(*keys) -> int:
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1, dtype=np.uint64)[0])


def stage_rng(seed: int, key: Sequence[int], salt: int) -> np.random.Generator:
    return np.random.default_rng(item_seed(seed, salt, *key))


def draw_augmentation(
    pools,
    rooms,
    seed: int,
    key: Sequence[int],
    n: int,
    has_voice: bool,
    subharm_prob: float = 0.0,
    period3_share: float = 0.5,
    subharm_min_f0_k2: float = 0.0,
    subharm_min_f0_k3: float = 0.0,
    subharm_max_depth: float = 0.36,
    subharm_max_tone: float = 0.08,
    musdb_boost_prob: float = 0.0,
    gain_swell_prob: float = 0.0,
    gain_step_prob: float = 0.0,
) -> Dict:
    rng = stage_rng(seed, key, SALT_PATTERN)
    pat_idx = int(rng.choice(len(PATTERNS), p=PATTERN_PROBS))
    pattern = PATTERN_NAMES[pat_idx]
    stages = PATTERN_STAGES[pattern]

    seg = np.zeros((SOURCE_SLOTS, n), dtype=np.float32)
    src_kind = np.zeros(SOURCE_SLOTS, dtype=np.int64)
    src_point = np.zeros(SOURCE_SLOTS, dtype=bool)
    alpha = np.zeros(SOURCE_SLOTS, dtype=np.float32)
    sir_db = np.zeros(SOURCE_SLOTS, dtype=np.float32)
    voiceless_dbfs = np.zeros(SOURCE_SLOTS, dtype=np.float32)
    n_sources = 0

    if "scene" in stages:
        rng = stage_rng(seed, key, SALT_SCENE)
        n_sources = 1 + int(rng.integers(SOURCE_SLOTS))
        usable = [p for p in pools if has_voice or p.label_safe]
        musdb_pools = [p for p in usable if getattr(p, "name", "") == "musdb" or getattr(p, "kind", "") == "stems"]
        force_musdb = bool(has_voice and musdb_pools and musdb_boost_prob > 0.0 and rng.random() < musdb_boost_prob)
        for j in range(n_sources):
            if force_musdb and j == 0:
                pool = musdb_pools[0]
            else:
                pool = usable[int(rng.integers(len(usable)))]
            src_point[j] = pool.point
            if pool.kind == "colored":
                src_kind[j] = SRC_COLORED
                alpha[j] = float(rng.uniform(*NOISE_ALPHA_RANGE))
                nrng = np.random.default_rng(item_seed(seed, SALT_NOISE, *key, j))
                seg[j] = nrng.standard_normal(n).astype(np.float32)
            else:
                src_kind[j] = SRC_POOL
                seg[j] = pool.draw_window(n, rng)
            if has_voice:
                sir_db[j] = float(rng.uniform(-3.0, 12.0) if (force_musdb and j == 0) else rng.uniform(*SIR_DB_RANGE))
            else:
                voiceless_dbfs[j] = float(rng.uniform(*VOICELESS_RMS_DBFS_RANGE))

    rir = [np.zeros(1, dtype=np.float32)] * (SOURCE_SLOTS + 1)
    rir_p = np.zeros(SOURCE_SLOTS + 1, dtype=np.int64)
    rir_on = np.zeros(SOURCE_SLOTS + 1, dtype=np.int64)
    if "room" in stages and rooms:
        rng = stage_rng(seed, key, SALT_ROOM)
        for slot in (0, *(j + 1 for j in range(n_sources) if src_point[j])):
            rir[slot], rir_p[slot] = rooms[int(rng.integers(len(rooms)))].draw(rng)
            rir_on[slot] = 1

    f_lo = f_hi = 0.0
    order = brickwall = codec = 0
    sat_drive = 0.0
    if "mic" in stages:
        rng = stage_rng(seed, key, SALT_MIC)
        f_lo = float(rng.choice(F_LO_CHOICES, p=F_LO_PROBS))
        f_hi = float(np.exp(rng.uniform(*np.log(F_HI_HZ_LOG_RANGE))))
        order = int(MIC_HALF_ORDER_CHOICES[int(rng.integers(len(MIC_HALF_ORDER_CHOICES)))])
        brickwall = int(rng.random() < BRICKWALL_PROB)
        if rng.random() < SAT_PROB:
            sat_drive = float(rng.uniform(1.5, 4.5))
        codec = int(stage_rng(seed, key, SALT_CODEC).random() < MP3_PROB)

    level_dbfs = 0.0
    if "level" in stages:
        level_dbfs = float(stage_rng(seed, key, SALT_LEVEL).uniform(*LEVEL_PEAK_DBFS_RANGE))

    subharm_k = 2
    subharm_depth = 0.0
    subharm_r2 = 0.0
    subharm_tone = 0.0
    subharm_phase = 0.0
    subharm_start = 0.0
    subharm_end = 1.0
    subharm_min_f0 = 0.0
    if subharm_prob > 0.0 and has_voice:
        srng = stage_rng(seed, key, SALT_SUBHARM)
        if srng.random() < subharm_prob:
            subharm_k = 2 if srng.random() < 1.0 - period3_share else 3
            subharm_min_f0 = float(subharm_min_f0_k2 if subharm_k == 2 else subharm_min_f0_k3)
            max_d = max(0.061, float(subharm_max_depth))
            subharm_depth = float(np.exp(srng.uniform(math.log(0.06), math.log(max_d))))
            if subharm_k == 3 and srng.random() < 0.55:
                subharm_r2 = float(srng.uniform(0.20, 0.75))
            if subharm_max_tone > 0.01 and srng.random() < 0.35:
                subharm_tone = float(np.exp(srng.uniform(math.log(0.01), math.log(float(subharm_max_tone)))))
            subharm_phase = float(srng.uniform(0.0, 2.0 * math.pi))
            if srng.random() < 0.50:
                span = float(srng.uniform(0.25, 0.75))
                subharm_start = float(srng.uniform(0.0, 1.0 - span))
                subharm_end = subharm_start + span

    gain_swell_db = 0.0
    gain_swell_phase = 0.0
    if gain_swell_prob > 0.0 and has_voice:
        grng = stage_rng(seed, key, SALT_SUBHARM + 1)
        if grng.random() < gain_swell_prob:
            gain_swell_db = float(grng.uniform(4.0, 10.0))
            gain_swell_phase = float(grng.uniform(0.0, 2.0 * math.pi))

    gain_step_db = 0.0
    gain_step_pos = 0.5
    if gain_step_prob > 0.0 and has_voice:
        st_rng = stage_rng(seed, key, SALT_SUBHARM + 2)
        if st_rng.random() < gain_step_prob:
            mag = float(st_rng.uniform(6.0, 18.0))
            gain_step_db = mag if st_rng.random() < 0.5 else -mag
            gain_step_pos = float(st_rng.uniform(0.20, 0.80))

    return {
        "stage_on": np.array([int(s in stages) for s in STAGE_ORDER], np.int64),
        "has_voice": np.int64(int(has_voice)),
        "seg": seg,
        "src_kind": src_kind,
        "alpha": alpha,
        "sir_db": sir_db,
        "voiceless_dbfs": voiceless_dbfs,
        "rir": rir,
        "rir_p": rir_p,
        "rir_on": rir_on,
        "f_lo": np.float32(f_lo),
        "f_hi": np.float32(f_hi),
        "order": np.int64(order),
        "brickwall": np.int64(brickwall),
        "sat_drive": np.float32(sat_drive),
        "codec": np.int64(codec),
        "level_dbfs": np.float32(level_dbfs),
        "subharm_k": np.int64(subharm_k),
        "subharm_depth": np.float32(subharm_depth),
        "subharm_r2": np.float32(subharm_r2),
        "subharm_tone": np.float32(subharm_tone),
        "subharm_phase": np.float32(subharm_phase),
        "subharm_start": np.float32(subharm_start),
        "subharm_end": np.float32(subharm_end),
        "subharm_min_f0": np.float32(subharm_min_f0),
        "gain_swell_db": np.float32(gain_swell_db),
        "gain_swell_phase": np.float32(gain_swell_phase),
        "gain_step_db": np.float32(gain_step_db),
        "gain_step_pos": np.float32(gain_step_pos),
    }


def _rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(x.pow(2).mean(dim=-1))


def shape_colored(white: torch.Tensor, alpha: torch.Tensor, sr: int) -> torch.Tensor:
    L = white.shape[-1]
    f = torch.fft.rfftfreq(L, 1.0 / sr, device=white.device)
    fmin = max(NOISE_FMIN_HZ, sr / L)
    scale = torch.clamp(f, min=fmin).unsqueeze(0) ** (-alpha.unsqueeze(-1) / 2.0)
    spec = torch.fft.rfft(white) * scale
    spec[..., 0] = 0.0
    n = torch.fft.irfft(spec, n=L)
    return n / (_rms(n) + RMS_FLOOR).unsqueeze(-1)


def voiced_power(chunk: torch.Tensor, per: torch.Tensor, hop: int) -> torch.Tensor:
    N = chunk.shape[-1]
    F_len = per.shape[-1]
    frame = torch.clamp((torch.arange(N, device=chunk.device) + hop // 2) // hop, max=F_len - 1)
    mask = (torch.nan_to_num(per, nan=0.0)[:, frame] >= VOICED_THRESHOLD).float()
    cnt = mask.sum(dim=-1)
    pw = (chunk.pow(2) * mask).sum(dim=-1) / torch.clamp(cnt, min=1.0) + POWER_FLOOR
    fallback = chunk.pow(2).mean(dim=-1)
    return torch.where(cnt > 0, pw, fallback)


def active_power(seg: torch.Tensor, sr: int) -> torch.Tensor:
    L = seg.shape[-1]
    w = int(ACTIVE_WIN_S * sr)
    h = int(ACTIVE_HOP_S * sr)
    if w > L:
        return seg.pow(2).mean(dim=-1)
    pw = seg.unfold(-1, w, h).pow(2).mean(dim=-1)
    db = 10.0 * torch.log10(pw + POWER_FLOOR)
    keep = (db >= db.amax(dim=-1, keepdim=True) - ACTIVE_CUT_DB).float()
    return (pw * keep).sum(dim=-1) / torch.clamp(keep.sum(dim=-1), min=1.0)


def apply_codec(y: torch.Tensor, idx: torch.Tensor, sr: int, lo: int) -> torch.Tensor:
    global _codec_pool
    if not _check_mp3_support():
        return y
    sel = torch.nonzero(idx != 0, as_tuple=False).squeeze(-1)
    if not sel.numel():
        return y
    start = max(0, lo - int(CODEC_LEAD_S * sr))
    host = y[sel, start:].detach().to("cpu", torch.float32).numpy()
    n = host.shape[-1]

    def code_one(j: int) -> np.ndarray:
        src = host[j]
        peak = float(np.abs(src).max())
        g = 1.0 / peak if peak > RMS_FLOOR else 1.0
        buf = io.BytesIO()
        with sf.SoundFile(buf, "w", samplerate=sr, channels=1, format="MP3", subtype="MPEG_LAYER_III") as fh:
            fh.write((src * g).astype(np.float32))
        buf.seek(0)
        z, _ = sf.read(buf, dtype="float32", always_2d=False)
        if len(z) != n:
            return src
        return z / g

    if _codec_pool is None:
        _codec_pool = ThreadPoolExecutor(max_workers=CODEC_THREADS)
    out = np.stack(list(_codec_pool.map(code_one, range(host.shape[0]))))
    z = torch.from_numpy(out).to(y.device, y.dtype)
    y[sel, start:] = match_level(z, y[sel, start:], lo - start)
    return y


def butter_logmag2(lt: torch.Tensor, fc: torch.Tensor, order: torch.Tensor, sr: int, highpass: bool) -> torch.Tensor:
    nyq = sr / 2.0
    wn = torch.clamp(fc / nyq, min=NORM_FREQ_MIN, max=NORM_FREQ_MAX)
    ltc = torch.log(torch.tan(math.pi * wn / 2.0))
    z = 2.0 * order.unsqueeze(-1) * (lt.unsqueeze(0) - ltc.unsqueeze(-1))
    return torch.nn.functional.logsigmoid(z if highpass else -z)


def min_phase(logmag: torch.Tensor, n: int) -> torch.Tensor:
    c = torch.fft.irfft(logmag, n=n)
    w = torch.zeros(n, device=logmag.device, dtype=c.dtype)
    w[0] = 1.0
    w[1 : (n + 1) // 2] = 2.0
    if n % 2 == 0:
        w[n // 2] = 1.0
    return torch.exp(torch.fft.rfft(c * w, n=n))


def match_level(y: torch.Tensor, ref: torch.Tensor, lo: int) -> torch.Tensor:
    r = _rms(ref[..., lo:])
    ry = _rms(y[..., lo:])
    scale = torch.where((r > RMS_FLOOR) & (ry > RMS_FLOOR), r / ry, torch.ones_like(r))
    return y * scale.unsqueeze(-1)


def convolve_aligned(sig: torch.Tensor, h: torch.Tensor, p: torch.Tensor, L: int) -> torch.Tensor:
    nfft = 1 << (sig.shape[-1] + h.shape[-1] - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(sig, nfft) * torch.fft.rfft(h, nfft), nfft)
    idx = p.unsqueeze(-1) + torch.arange(L, device=sig.device)
    return torch.gather(y, -1, idx)


def _sample_pitch(frames: torch.Tensor, length: int, hop: int) -> torch.Tensor:
    """Frame i is measured at sample i * hop. Hold the final value to the end."""
    index = torch.arange(length, device=frames.device)
    left = (index // hop).clamp_max(frames.shape[-1] - 1)
    right = (left + 1).clamp_max(frames.shape[-1] - 1)
    return torch.lerp(frames[:, left], frames[:, right], (index % hop).float() / hop)


def apply_subharmonic_roughness(
    target: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    ctx: int,
    hop_size: int = DEFAULT_HOP_SIZE,
) -> torch.Tensor:
    """Apply phase-locked period-2 / period-3 vocal subharmonic roughness on GPU.

    Simulates vocal roughness / period-doubling / period-tripling (weak sidebands at
    (n +/- 1/k) * f0 and optional faint f0/k undertone) while preserving perceptual pitch f0.
    """
    depth = batch.get("subharm_depth")
    pitch_full = batch.get("pitch_full")
    if depth is None or pitch_full is None:
        return target
    rows = torch.nonzero(depth > 0.0, as_tuple=False).squeeze(-1)
    if not rows.numel():
        return target

    sr = float(SAMPLE_RATE)
    x_out = target[rows, ctx:]  # [R, L_out]
    R, L_out = x_out.shape
    if L_out <= 0:
        return target

    f0_frames = torch.nan_to_num(pitch_full[rows].float(), nan=0.0).clamp_min(0.0)
    f0_s = _sample_pitch(f0_frames, L_out, hop_size)

    k = batch["subharm_k"][rows].float().unsqueeze(-1).clamp_min(2.0)  # [R, 1]
    d = depth[rows].float().unsqueeze(-1)
    r2 = batch["subharm_r2"][rows].float().unsqueeze(-1)
    tone = batch["subharm_tone"][rows].float().unsqueeze(-1)
    phase0 = batch["subharm_phase"][rows].double().unsqueeze(-1)
    s0 = batch["subharm_start"][rows].float().unsqueeze(-1)
    s1 = batch["subharm_end"][rows].float().unsqueeze(-1)

    # Only modulate where f0/k lies within the audible pitch grid (>= C1) and >= optional floor
    min_f0_floor = 32.7 * k
    if "subharm_min_f0" in batch:
        min_f0_floor = torch.maximum(min_f0_floor, batch["subharm_min_f0"][rows].float().unsqueeze(-1))
    voiced = f0_s >= min_f0_floor
    # Integrate phase in float64 to avoid precision drift over multi-second chunks
    dphi = (2.0 * math.pi / sr) * (f0_s.double() / k.double())
    phi = (phase0 + torch.cumsum(dphi, dim=-1)).float()

    # Smooth burst gate with 30 ms raised-cosine edges
    t_norm = torch.linspace(0.0, 1.0, L_out, device=target.device, dtype=torch.float32).unsqueeze(0)
    ramp = max(1e-3, 480.0 / float(L_out))
    rise = ((t_norm - s0) / ramp).clamp(0.0, 1.0)
    fall = ((s1 - t_norm) / ramp).clamp(0.0, 1.0)
    gate = 0.5 - 0.5 * torch.cos(math.pi * torch.minimum(rise, fall))
    env = gate * voiced.float()

    mod = 1.0 + env * d * (torch.cos(phi) + r2 * torch.cos(2.0 * phi))
    y_out = x_out * mod

    if (tone > 0.0).any():
        v_mask = voiced.float()
        v_rms = torch.sqrt(
            (x_out.pow(2) * v_mask).sum(dim=-1, keepdim=True) / v_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            + POWER_FLOOR
        )
        sub_sig = torch.sin(phi) + 0.5 * r2 * torch.sin(2.0 * phi)
        y_out = y_out + env * tone * v_rms * sub_sig

    y_out = match_level(y_out, x_out, 0)
    out = target.clone()
    out[rows, ctx:] = y_out
    return out


def render(batch: Dict[str, torch.Tensor], ctx: int, hop_size: int = DEFAULT_HOP_SIZE) -> torch.Tensor:
    """Render acoustic degradations on GPU in float32, returning [B, T - ctx]."""
    sr = SAMPLE_RATE
    audio = batch["audio"].float()
    B, T = audio.shape
    C = ctx
    stage_on = batch["stage_on"]

    def rows_of(stage: str) -> torch.Tensor:
        return torch.nonzero(stage_on[:, STAGE_ORDER.index(stage)].bool(), as_tuple=False).squeeze(-1)

    scene_rows, mic_rows, room_rows = rows_of("scene"), rows_of("mic"), rows_of("room")
    target = apply_subharmonic_roughness(audio, batch, C, hop_size)
    if "gain_swell_db" in batch:
        sw_db = batch["gain_swell_db"].float()
        sw_rows = torch.nonzero(sw_db > 0.0, as_tuple=False).squeeze(-1)
        if sw_rows.numel():
            sw_ph = batch["gain_swell_phase"][sw_rows].float().unsqueeze(-1)
            t_grid = torch.linspace(0.0, 2.0 * math.pi, T - C, device=audio.device, dtype=torch.float32).unsqueeze(0)
            env_db = (0.5 * sw_db[sw_rows].unsqueeze(-1)) * torch.cos(t_grid + sw_ph)
            env = torch.pow(10.0, env_db / 20.0)
            t_sw = target.clone()
            t_sw[sw_rows, C:] = match_level(target[sw_rows, C:] * env, target[sw_rows, C:], 0)
            target = t_sw
    parts = torch.zeros(B, SOURCE_SLOTS, T, device=audio.device)

    if scene_rows.numel():
        rows = scene_rows
        seg = batch["seg"][rows].float()
        kind = batch["src_kind"][rows]
        col = torch.nonzero(kind.reshape(-1) == SRC_COLORED, as_tuple=False).squeeze(-1)
        flat = seg.reshape(-1, T)
        if col.numel():
            flat[col] = shape_colored(flat[col], batch["alpha"][rows].reshape(-1)[col], sr)
        hv = batch["has_voice"][rows].bool()
        sig_pow = voiced_power(audio[rows][:, C:], batch["periodicity"][rows], hop_size)
        act = active_power(seg[..., C:], sr)
        mean_pow = seg[..., C:].pow(2).mean(dim=-1)
        sir = batch["sir_db"][rows]
        dbfs = batch["voiceless_dbfs"][rows]
        s_voiced = torch.sqrt(sig_pow.unsqueeze(-1) / (10.0 ** (sir / 10.0) * act + POWER_FLOOR))
        s_voiced = torch.where(act > POWER_FLOOR, s_voiced, torch.zeros_like(s_voiced))
        s_quiet = 10.0 ** (dbfs / 20.0) / (torch.sqrt(mean_pow) + RMS_FLOOR)
        s_quiet = torch.where(mean_pow > POWER_FLOOR, s_quiet, torch.zeros_like(s_quiet))
        scale = torch.where(hv.unsqueeze(-1), s_voiced, s_quiet)
        active = (kind != SRC_EMPTY).float()
        parts[rows] = seg * scale.unsqueeze(-1) * active.unsqueeze(-1)

    if room_rows.numel():
        rows = room_rows
        sig = torch.cat([target[rows].unsqueeze(1), parts[rows]], dim=1)
        h = batch["rir"][rows].float()
        on = batch["rir_on"][rows].bool()
        wet = convolve_aligned(
            sig.reshape(-1, T), h.reshape(-1, h.shape[-1]), batch["rir_p"][rows].reshape(-1), T
        )
        wet = match_level(wet.reshape(len(rows), SOURCE_SLOTS + 1, T), sig, C)
        mixed = torch.where(on.unsqueeze(-1), wet, sig)
        t2 = target.clone()
        t2[rows] = mixed[:, 0]
        target = t2
        p2 = parts.clone()
        p2[rows] = mixed[:, 1:]
        parts = p2

    y = target + parts.sum(dim=1)

    if mic_rows.numel():
        rows = mic_rows
        x = y[rows]
        P = min(REFLECT_PAD, T - 1)
        left = 2.0 * x[:, :1] - x[:, 1 : P + 1].flip(-1)
        right = 2.0 * x[:, -1:] - x[:, -P - 1 : -1].flip(-1)
        xe = torch.cat([left, x, right], dim=-1)
        f = torch.fft.rfftfreq(T + 2 * P, 1.0 / sr, device=x.device)
        ordr = batch["order"][rows].float()
        lt = torch.log(
            torch.tan(torch.clamp(math.pi * f / sr, min=TAN_ARG_MIN, max=math.pi / 2 - TAN_ARG_MARGIN))
        )
        la_hp = butter_logmag2(lt, batch["f_lo"][rows], ordr, sr, True)
        nyq = sr / 2.0
        w_lo = torch.clamp(batch["f_lo"][rows] / nyq, min=NORM_FREQ_MIN, max=NORM_FREQ_MAX)
        fhi = torch.clamp(batch["f_hi"][rows] / nyq, min=NORM_FREQ_MIN, max=NORM_FREQ_MAX)
        fhi = torch.maximum(fhi, w_lo + CORNER_GAP) * nyq
        la_lp = butter_logmag2(lt, fhi, ordr, sr, False)
        wall = batch["brickwall"][rows].bool().unsqueeze(-1)
        edge = (f.unsqueeze(0) - fhi.unsqueeze(-1)) / BRICKWALL_EDGE_HZ
        la_lp = torch.where(wall, torch.nn.functional.logsigmoid(-edge), la_lp)
        H = min_phase(la_hp + la_lp, T + 2 * P)
        z = torch.fft.irfft(torch.fft.rfft(xe) * H, n=T + 2 * P)[:, P : P + T]
        z = match_level(z, x, C)

        # Optional soft preamp saturation / clipping on mic rows
        drive = batch["sat_drive"][rows]
        sat_on = drive > 0.0
        if sat_on.any():
            peak_z = z.abs().amax(dim=-1, keepdim=True).clamp_min(RMS_FLOOR)
            zn = z / peak_z
            sat_z = torch.tanh(zn * drive.unsqueeze(-1)) / torch.tanh(drive.clamp_min(1e-3)).unsqueeze(-1)
            sat_z = match_level(sat_z * peak_z, z, C)
            z = torch.where(sat_on.unsqueeze(-1), sat_z, z)

        y2 = y.clone()
        y2[rows] = z
        y = y2

    y = apply_codec(y, batch["codec"], sr, C)

    y = y[:, C:]
    if "gain_step_db" in batch:
        gs_db = batch["gain_step_db"].float()
        gs_rows = torch.nonzero(gs_db != 0.0, as_tuple=False).squeeze(-1)
        if gs_rows.numel():
            L_out = y.shape[-1]
            pos = batch["gain_step_pos"][gs_rows].float().unsqueeze(-1)
            t_norm = torch.linspace(0.0, 1.0, L_out, device=y.device, dtype=torch.float32).unsqueeze(0)
            ramp = max(1e-3, 640.0 / float(max(1, L_out)))  # 40 ms smooth step transition
            alpha_s = ((t_norm - (pos - 0.5 * ramp)) / ramp).clamp(0.0, 1.0)
            gate = 0.5 - 0.5 * torch.cos(math.pi * alpha_s)
            env = torch.pow(10.0, (gate * gs_db[gs_rows].unsqueeze(-1)) / 20.0)
            y_gs = y.clone()
            y_gs[gs_rows] = match_level(y[gs_rows] * env, y[gs_rows], 0)
            y = y_gs
    level_rows = rows_of("level")
    if level_rows.numel():
        rows = level_rows
        peak = y[rows].abs().amax(dim=-1)
        gain = torch.where(
            peak > 0,
            10.0 ** (batch["level_dbfs"][rows] / 20.0) / torch.clamp(peak, min=PEAK_DIVIDE_FLOOR),
            torch.ones_like(peak),
        )
        y2 = y.clone()
        y2[rows] = y[rows] * gain.unsqueeze(-1)
        y = y2

    peak = y.abs().amax(dim=-1)
    guard = torch.where(peak > 1.0, 1.0 / peak, torch.ones_like(peak))
    return y * guard.unsqueeze(-1)


class Pool:
    """Indexed FLAC audio pool for noise/babble/music background augmentation."""

    def __init__(self, entry: dict, pools_root: str):
        self.name = entry["name"]
        self.kind = entry.get("kind", "")
        self.point = bool(entry.get("point", False))
        self.label_safe = bool(entry.get("label_safe", False))
        self.dir = os.path.join(pools_root, entry["name"])
        self.path = os.path.join(self.dir, "pool.flac")
        self.index = {}
        self.offsets = np.zeros(1, dtype=np.int64)
        if self.kind == "colored":
            return
        with open(os.path.join(self.dir, "index.json")) as fh:
            self.index = json.load(fh)
        self.offsets = np.asarray(self.index["offsets"], dtype=np.int64)
        frames = sf.info(self.path).frames
        if int(self.offsets[-1]) != frames:
            raise RuntimeError(
                f"{self.name}: index.json ends at {int(self.offsets[-1])} but pool.flac has {frames}"
            )

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def _read(self, i: int, start: int, frames: int) -> np.ndarray:
        lo, hi = int(self.offsets[i]), int(self.offsets[i + 1])
        audio, _ = sf.read(
            self.path,
            start=lo + int(start),
            frames=int(frames),
            dtype="float32",
        )
        return audio

    def draw_window(self, n: int, rng: np.random.Generator) -> np.ndarray:
        i = int(rng.integers(len(self)))
        m = int(self.offsets[i + 1] - self.offsets[i])
        if m >= n:
            s = int(rng.integers(0, m - n + 1))
            return self._read(i, s, n)
        x = self._read(i, 0, m)
        reps = (n + m - 1) // m
        return np.tile(x, reps)[:n]


class RoomPool(Pool):
    """Indexed room impulse response (RIR) pool with aligned direct-path indices."""

    def __init__(self, entry: dict, pools_root: str):
        super().__init__(entry, pools_root)
        self.p = self.index["p"]

    def draw(self, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        i = int(rng.integers(len(self)))
        return self._read(i, 0, int(self.offsets[i + 1] - self.offsets[i])), int(self.p[i])


def load_pools(pools_root: str) -> Tuple[List[Pool], List[RoomPool]]:
    with open(os.path.join(pools_root, "pools.json")) as fh:
        declared = json.load(fh)
    return (
        [Pool(e, pools_root) for e in declared["pools"]],
        [RoomPool(e, pools_root) for e in declared["rooms"]],
    )
