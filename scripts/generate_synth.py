"""Generate SynthSing: exact mathematical F0 singing & extreme-register training corpus.

Zero label noise (exact continuous F0 by construction, sampled at exact 10 ms centers
k * 160 / 16000) and zero overlap with held-out evaluation corpora.

Covers challenging vocal regimes that expose weaknesses in standard pitch estimators:
  1. Extreme soprano & whistle register (650 - 2080 Hz)
  2. Bass & sub-bass / glottal fry (34 - 90 Hz)
  3. Expressive wide/fast vibrato (4.5 - 8.0 Hz rate, 20 - 150 cents depth)
  4. Rapid melismas, portamento glides, and arpeggiated jumps
  5. Breathy & airy singing (varying HNR -2 to +28 dB + exact voiced/unvoiced transitions)
  6. Missing-fundamental & unusual spectral tilts (prevents octave-up & octave-down errors)
  7. WORLD resynthesized voices with exact imposed musical F0 contours using spectral
     envelopes extracted ONLY from training split speech (PTDB/CMUArctic/MOCHA)
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyworld as pw
import soundfile as sf
from scipy.signal import butter, sosfilt
from tqdm import tqdm

SAMPLE_RATE = 16000
HOP_SIZE = 160  # 10 ms = 100 Hz native

# Vowel formant centers (F1, F2, F3 in Hz) and bandwidths (Hz)
VOWEL_FORMANTS = (
    ((730, 1090, 2440), (80, 110, 140)),  # /a/
    ((270, 2290, 3010), (60, 100, 140)),  # /i/
    ((300, 870, 2240), (65, 100, 130)),   # /u/
    ((530, 1840, 2480), (70, 105, 135)),  # /e/
    ((570, 840, 2410), (75, 100, 135)),   # /o/
    ((660, 1720, 2410), (80, 110, 140)),  # /ae/
    ((440, 1020, 2240), (70, 100, 130)),  # /uh/
)


def _generate_melody_contour(
    rng: np.random.Generator,
    n_samples: int,
    regime: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate sample-level exact (f0_sample, voiced_sample, env_sample) for a clip."""
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    f0 = np.zeros(n_samples, dtype=np.float64)
    voiced = np.zeros(n_samples, dtype=bool)
    env = np.zeros(n_samples, dtype=np.float64)

    if regime == "whistle":
        f_lo, f_hi = 750.0, 2050.0
    elif regime == "soprano":
        f_lo, f_hi = 320.0, 1350.0
    elif regime == "bass_fry":
        f_lo, f_hi = 35.0, 110.0
    elif regime == "wide_vibrato":
        f_lo, f_hi = 140.0, 900.0
    elif regime == "missing_f0":
        f_lo, f_hi = 80.0, 600.0
    elif regime == "breathy":
        f_lo, f_hi = 120.0, 850.0
    else:  # general_singing / glissando
        f_lo, f_hi = 65.0, 1150.0

    pos = int(rng.uniform(0.05, 0.25) * SAMPLE_RATE)
    while pos < n_samples - int(0.15 * SAMPLE_RATE):
        # Note or phrase segment
        seg_dur = float(rng.uniform(0.22, 1.45))
        seg_len = min(int(seg_dur * SAMPLE_RATE), n_samples - pos)
        if seg_len < int(0.12 * SAMPLE_RATE):
            break

        # Choose base pitch in log space
        base_f0 = float(np.exp(rng.uniform(math.log(f_lo), math.log(f_hi))))
        local_t = np.arange(seg_len, dtype=np.float64) / SAMPLE_RATE

        # Pitch trajectory: held note, glissando, or multi-step melisma
        style = rng.choice(["held", "glide", "melisma"], p=[0.45, 0.30, 0.25])
        log_contour = np.full(seg_len, math.log(base_f0), dtype=np.float64)

        if style == "glide":
            shift_st = float(rng.uniform(-7.0, 7.0))
            end_f0 = float(np.clip(base_f0 * (2.0 ** (shift_st / 12.0)), 34.0, 2060.0))
            # Smooth S-curve or linear log glide
            frac = local_t / max(seg_dur, 1e-3)
            if rng.random() < 0.5:
                frac = 0.5 - 0.5 * np.cos(np.pi * frac)
            log_contour = math.log(base_f0) + frac * (math.log(end_f0) - math.log(base_f0))
        elif style == "melisma":
            n_steps = int(rng.integers(2, 6))
            step_len = seg_len // n_steps
            cur_log = math.log(base_f0)
            for s in range(n_steps):
                a = s * step_len
                b = seg_len if s == n_steps - 1 else (s + 1) * step_len
                if s > 0:
                    step_st = float(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5, 7]))
                    cur_log = float(np.clip(cur_log + step_st * math.log(2.0) / 12.0, math.log(34.0), math.log(2060.0)))
                log_contour[a:b] = cur_log
            # Smooth rapid transitions over ~15-30 ms (realistic portamento)
            k = max(3, int(rng.uniform(0.012, 0.035) * SAMPLE_RATE))
            kernel = np.hanning(k)
            kernel /= kernel.sum()
            log_contour = np.convolve(np.pad(log_contour, (k // 2, k - 1 - k // 2), mode="edge"), kernel, mode="valid")

        # Add expressive vibrato
        vib_prob = 0.95 if regime == "wide_vibrato" else 0.65
        if rng.random() < vib_prob:
            vib_rate = float(rng.uniform(4.2, 8.2))
            vib_cents = float(rng.uniform(45.0, 150.0) if regime == "wide_vibrato" else rng.uniform(12.0, 75.0))
            vib_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            # Natural delayed vibrato onset
            onset_t = float(rng.uniform(0.0, min(0.25, seg_dur * 0.4)))
            vib_ramp = np.clip((local_t - onset_t) / 0.12, 0.0, 1.0)
            log_contour += vib_ramp * (vib_cents / 1200.0) * math.log(2.0) * np.sin(2.0 * math.pi * vib_rate * local_t + vib_phase)

        seg_f0 = np.clip(np.exp(log_contour), 34.0, 2070.0)
        f0[pos : pos + seg_len] = seg_f0
        voiced[pos : pos + seg_len] = True

        # Smooth ADSR amplitude envelope
        atk = min(int(rng.uniform(0.015, 0.08) * SAMPLE_RATE), seg_len // 3)
        rel = min(int(rng.uniform(0.02, 0.12) * SAMPLE_RATE), seg_len // 3)
        seg_env = np.ones(seg_len, dtype=np.float64)
        if atk > 0:
            seg_env[:atk] = 0.5 - 0.5 * np.cos(np.pi * np.arange(atk) / atk)
        if rel > 0:
            seg_env[-rel:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(rel) / rel)
        # Dynamic level variation per phrase
        seg_env *= float(rng.uniform(0.45, 1.0))
        env[pos : pos + seg_len] = seg_env

        # Inter-phrase gap (breath / consonant pause / silence)
        gap = int(rng.uniform(0.06, 0.45) * SAMPLE_RATE)
        pos += seg_len + gap

    return f0, voiced, env


def _synth_formant_harmonic(
    rng: np.random.Generator,
    n_samples: int,
    regime: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize alias-free formant-shaped harmonic singing + breathy aspiration + unvoiced consonants."""
    f0, voiced, env = _generate_melody_contour(rng, n_samples, regime)

    # Continuous instantaneous phase from exact f0(t)
    inst_freq = np.where(voiced, f0, 0.0)
    phase = (2.0 * math.pi / SAMPLE_RATE) * np.cumsum(inst_freq)

    # Spectral envelope: smooth sum of 3 vowel formants (slowly morphing between 2 vowels!)
    (f1a, f2a, f3a), (b1a, b2a, b3a) = VOWEL_FORMANTS[int(rng.integers(len(VOWEL_FORMANTS)))]
    (f1b, f2b, f3b), (b1b, b2b, b3b) = VOWEL_FORMANTS[int(rng.integers(len(VOWEL_FORMANTS)))]
    morph = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, n_samples))
    # Slight singer vocal-tract length scaling (higher formants for soprano, lower for bass)
    vtl = float(rng.uniform(1.05, 1.25) if regime in ("whistle", "soprano") else rng.uniform(0.85, 1.12))
    F1 = (f1a + morph * (f1b - f1a)) * vtl
    F2 = (f2a + morph * (f2b - f2a)) * vtl
    F3 = (f3a + morph * (f3b - f3a)) * vtl
    B1, B2, B3 = float(b1a), float(b2a), float(b3a)

    # Spectral tilt (steep for flute/falsetto/whistle, flat/bright for belt/fry)
    if regime == "whistle":
        tilt = float(rng.uniform(2.2, 4.0))
        max_h = 8
    elif regime == "bass_fry":
        tilt = float(rng.uniform(0.6, 1.3))
        max_h = 40
    elif regime == "breathy":
        tilt = float(rng.uniform(1.5, 2.8))
        max_h = 20
    else:
        tilt = float(rng.uniform(0.9, 2.2))
        max_h = 28

    nyquist = SAMPLE_RATE * 0.48
    sig = np.zeros(n_samples, dtype=np.float64)

    # Optional fundamental attenuation for missing_f0 regime (or 15% of general clips)
    f0_gain = float(rng.uniform(0.0, 0.12)) if regime == "missing_f0" else float(rng.uniform(0.3, 1.4))
    odd_even_bias = float(rng.uniform(0.4, 1.6))  # hollow/clarinet-like vs sawtooth-like

    for k in range(1, max_h + 1):
        fk = k * inst_freq
        active = voiced & (fk < nyquist)
        if not np.any(active):
            break
        # Spectral rolloff + formant resonance gains
        base_amp = (1.0 / (k ** tilt)) * (f0_gain if k == 1 else (odd_even_bias if k % 2 == 1 else 1.0))
        # Lorentzian formant shaping
        g1 = 1.0 / np.sqrt(1.0 + ((fk - F1) / B1) ** 2)
        g2 = 0.7 / np.sqrt(1.0 + ((fk - F2) / B2) ** 2)
        g3 = 0.4 / np.sqrt(1.0 + ((fk - F3) / B3) ** 2)
        # Keep slight direct harmonic floor so whistle notes above formants remain clean
        formant_g = 0.25 + g1 + g2 + g3
        amp = np.where(active, base_amp * formant_g, 0.0)
        h_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        sig += amp * np.sin(k * phase + h_phase)

    sig *= env

    # Add breathy aspiration noise during voiced segments & unvoiced fricative bursts in gaps
    rms_v = float(np.sqrt(np.mean(sig[voiced] ** 2))) if np.any(voiced) else 0.1
    white = rng.standard_normal(n_samples)
    # Band-shape aspiration noise (1.2 - 6.5 kHz)
    sos_asp = butter(3, [1200.0, 6500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    asp = sosfilt(sos_asp, white)
    asp /= float(np.sqrt(np.mean(asp ** 2)) + 1e-8)

    if regime == "breathy":
        hnr_db = float(rng.uniform(-1.0, 12.0))
    else:
        hnr_db = float(rng.uniform(10.0, 32.0))
    asp_gain = rms_v * (10.0 ** (-hnr_db / 20.0))
    sig += asp * env * asp_gain

    # Add realistic unvoiced consonant / breath bursts in ~45% of silent gaps (teaches crisp VUV!)
    if rng.random() < 0.75:
        unv_mask = ~voiced
        sos_fric = butter(3, [float(rng.uniform(1800.0, 3800.0)), 7200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        fric = sosfilt(sos_fric, rng.standard_normal(n_samples))
        fric /= float(np.sqrt(np.mean(fric ** 2)) + 1e-8)
        # Place short 40-150 ms bursts inside unvoiced spans
        burst_env = np.zeros(n_samples, dtype=np.float64)
        idx_u = np.flatnonzero(unv_mask)
        if len(idx_u) > 800:
            for _ in range(int(rng.integers(1, 5))):
                s = int(rng.choice(idx_u))
                dur = int(rng.uniform(0.04, 0.16) * SAMPLE_RATE)
                e = min(n_samples, s + dur)
                if np.all(unv_mask[s:e]) and e - s > 200:
                    w = np.hanning(e - s)
                    burst_env[s:e] = np.maximum(burst_env[s:e], w * float(rng.uniform(0.05, 0.35)) * rms_v)
        sig += fric * burst_env

    # Peak normalize cleanly
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig / peak * float(rng.uniform(0.5, 0.92))

    # Extract EXACT 10 ms frame labels centered at sample k * HOP_SIZE
    n_frames = n_samples // HOP_SIZE
    centers = np.arange(n_frames) * HOP_SIZE
    pitch_10ms = np.where(voiced[centers] & (env[centers] >= 0.04), f0[centers], 0.0).astype(np.float32)
    # Mark ultra-quiet ramp edges (0 < env < 0.04) as untrusted so boundaries stay crisp
    trusted_10ms = ~((voiced[centers]) & (env[centers] < 0.04))
    return sig.astype(np.float32), pitch_10ms, trusted_10ms


def _synth_world_resynth(
    rng: np.random.Generator,
    donor_flacs: List[str],
    n_samples: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resynthesize a donor training-split speech spectral envelope with exact imposed singing F0."""
    # Pick random donor from train split (strictly train/ only!)
    donor_path = donor_flacs[int(rng.integers(len(donor_flacs)))]
    x, sr = sf.read(donor_path, dtype="float64")
    if sr != SAMPLE_RATE or len(x) < SAMPLE_RATE:
        return _synth_formant_harmonic(rng, n_samples, "general")
    if len(x) > n_samples:
        st = int(rng.integers(0, len(x) - n_samples + 1))
        x = x[st : st + n_samples]
    else:
        n_samples = (len(x) // HOP_SIZE) * HOP_SIZE
        x = x[:n_samples]

    # Analyze original speech to get realistic vocal-tract sp & ap
    f0_orig, t = pw.dio(x, SAMPLE_RATE, frame_period=10.0)
    f0_orig = pw.stonemask(x, f0_orig, t, SAMPLE_RATE)
    sp = pw.cheaptrick(x, f0_orig, t, SAMPLE_RATE)
    ap = pw.d4c(x, f0_orig, t, SAMPLE_RATE)

    n_frames = len(f0_orig)
    # Impose exact mathematical singing F0 contour on voiced spans of donor!
    voiced_orig = f0_orig > 0
    if voiced_orig.sum() < 15:
        return _synth_formant_harmonic(rng, n_samples, "general")

    # Random register transposition + smooth vibrato + musical pitch curve
    scale = float(np.exp(rng.uniform(math.log(0.45), math.log(4.5))))
    f0_new = f0_orig * scale
    # Add realistic singing vibrato
    t_sec = np.arange(n_frames, dtype=np.float64) * 0.01
    if rng.random() < 0.7:
        rate = float(rng.uniform(4.5, 7.5))
        depth = float(rng.uniform(15.0, 90.0))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        f0_new = np.where(voiced_orig, f0_new * (2.0 ** (depth / 1200.0 * np.sin(2.0 * math.pi * rate * t_sec + phase))), 0.0)

    # Clamp within supported synthesis range [42, 1650] Hz
    f0_new = np.where(voiced_orig, np.clip(f0_new, 42.0, 1650.0), 0.0)
    # Optional breathy aperiodicity scaling
    if rng.random() < 0.3:
        ap = np.clip(ap * float(rng.uniform(1.1, 1.8)), 0.0, 0.999)

    y = pw.synthesize(f0_new, sp, ap, SAMPLE_RATE, frame_period=10.0)
    target_len = n_frames * HOP_SIZE
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    if not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-5:
        return _synth_formant_harmonic(rng, n_samples, "general")
    y = y / float(np.max(np.abs(y))) * float(rng.uniform(0.5, 0.92))

    # Align frame count = len(y) // HOP_SIZE
    pitch_10ms = f0_new[:n_frames].astype(np.float32)
    trusted_10ms = np.ones(n_frames, dtype=bool)
    # Mask immediate 1-frame VUV transitions where WORLD window overlaps voiced/unvoiced
    trans = np.zeros(n_frames, dtype=bool)
    v = pitch_10ms > 0
    trans[1:] |= v[1:] != v[:-1]
    trans[:-1] |= v[1:] != v[:-1]
    trusted_10ms[trans] = False
    return y.astype(np.float32), pitch_10ms, trusted_10ms


def _gen_one(args: Tuple[int, int, str, List[str], str]):
    idx, seed, out_dir_str, donor_flacs, regime = args
    rng = np.random.default_rng(seed + idx * 104729)
    dur_s = float(rng.uniform(3.0, 7.0))
    n_samples = int(round(dur_s * SAMPLE_RATE / HOP_SIZE)) * HOP_SIZE

    if regime == "world_resynth" and donor_flacs:
        wav, pitch, trusted = _synth_world_resynth(rng, donor_flacs, n_samples)
    else:
        wav, pitch, trusted = _synth_formant_harmonic(rng, n_samples, regime)

    out_dir = Path(out_dir_str)
    sf.write(str(out_dir / "audio" / f"{idx:07d}.flac"), wav, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    np.savez_compressed(
        out_dir / "labels" / f"{idx:07d}.npz",
        pitch=pitch,
        trusted=trusted,
        hop_size=np.int32(HOP_SIZE),
    )
    voiced = pitch[trusted & (pitch > 0)]
    return len(wav) / SAMPLE_RATE, float(voiced.min()) if len(voiced) else 0.0, float(voiced.max()) if len(voiced) else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=Path("dataset/train"))
    parser.add_argument("--out", type=Path, default=Path("dataset/train/SynthSing"))
    parser.add_argument("--n-clips", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)

    # Collect donor speech files ONLY from training corpora (zero eval overlap!)
    donor_flacs = []
    for name in ("PTDB", "CMUArctic", "MOCHA"):
        d = args.train_root / name / "audio"
        if d.is_dir():
            donor_flacs.extend(str(p) for p in sorted(d.glob("*.flac")))
    print(f"[SynthSing] Found {len(donor_flacs)} train-split donor clips for WORLD resynthesis.", flush=True)

    regimes = [
        ("world_resynth", 0.28),
        ("soprano", 0.16),
        ("whistle", 0.14),
        ("wide_vibrato", 0.14),
        ("breathy", 0.12),
        ("bass_fry", 0.08),
        ("missing_f0", 0.08),
    ]
    rng = np.random.default_rng(args.seed)
    names, probs = zip(*regimes)
    chosen = rng.choice(names, size=args.n_clips, p=probs)

    tasks = [(i, args.seed, str(args.out), donor_flacs, str(chosen[i])) for i in range(args.n_clips)]
    total_s = 0.0
    fmin_seen, fmax_seen = 1e9, 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for sec, flo, fhi in tqdm(pool.map(_gen_one, tasks, chunksize=16), total=len(tasks), desc="SynthSing"):
            total_s += sec
            if flo > 0:
                fmin_seen = min(fmin_seen, flo)
            if fhi > 0:
                fmax_seen = max(fmax_seen, fhi)

    summary = {
        "corpus": "SynthSing",
        "clips": args.n_clips,
        "total_hours": round(total_s / 3600.0, 2),
        "fmin_hz": round(fmin_seen, 2),
        "fmax_hz": round(fmax_seen, 2),
        "hop_size": HOP_SIZE,
        "regime_counts": {k: int(np.sum(chosen == k)) for k in names},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[SynthSing] Done: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
