# HSPE — Harmonic-Spectral Pitch Estimation

**HSPE** is a standalone neural fundamental frequency ($F_0$) and calibrated voicing-confidence estimator engineered for state-of-the-art pitch accuracy, sub-10-cent micro-pitch precision, noise/reverb robustness, and ultra-fast single-core CPU inference (`71–96×` real-time in self-contained float32 ONNX).

## Architecture Overview

1. **Native `100 Hz` (`hop = 160` @ `16 kHz` = `10 ms`) Grid** — Exact centered frame alignment (`0.00 ms` chirp lag in offline `TimeSym` mode) covering 6 full octaves (`32.7–2134 Hz`, C1–C7+) in a single pass.
2. **Exact-Multiple Multi-Resolution Complex STFT (`480, 960, 1920` = `30, 60, 120 ms`)** — Integer multiples of `hop = 160` eliminate `Gather` overhead during ONNX framing via zero-scatter `Reshape + Concat` and 2-stage Cooley-Tukey factored DFT.
3. **Gain-Invariant RMS-Normalized Log-Magnitude + Shift-Equivariant Phase Coherence / IFD** — Per-frame RMS-normalized log-magnitude paired with rotated adjacent cross-spectrum (`conj(S[t-1]) · S[t] · exp(-i 2π f_r H / sr)`, zero `atan2` ops) gives direct sub-bin instantaneous frequency resolution (`<10c` vibrato) and cleanly separates phase-coherent harmonics from diffuse reverberation and broadband noise.
4. **Exact-Slice Harmonic & Inter-Harmonic Valley Stacking (`B = 36` or `48` bins/oct)** — Stacks subharmonic (`0.5`), fundamental (`1.0`), inter-harmonic valleys (`1.5, 2.5`), and overtones (`2..8`) across the pitch grid using contiguous slicing (`0.0–2.2c` alignment), collapsing octave and subharmonic errors without running backbone compute above `2.1 kHz`.
5. **NCHWc-ReLU Factorized Harmo-Temporal TCN + Strategic Temporal FiLM** — Multi-scale dilated temporal receptive field (`±360 ms` offline `TimeSym`; `30–40 ms` bounded lookahead in causal `tcn_realtime` streaming mode), plus an optional `FrequencySubsampleBiGRU` variant for controlled sequence-modeling ablations.
6. **Distribution-Aware Multi-Cue Confidence Head** — Combines pitch-distribution attention-pooled features, entropy, peak margin, octave/fifth competition overlap, spectral flatness, energy-weighted phase coherence, and multi-band loudness into a Platt-calibrated `Pr(voiced ∧ |err| ≤ 50c)` correctness head plus an auxiliary voicing head.

## Variants & Verified 1-Core CPU ONNX Profiles

Measured pinned to 1 CPU core (`OMP_NUM_THREADS=1`, AMD Ryzen 5 5600, ONNX Runtime CPU, float32):

| Preset | Mode | Params | ONNX Size | 1-Core CPU Speed | Receptive Field | Streaming Diff |
|---|---|---:|---:|---:|---|---:|
| `tcn_offline` | Offline `TimeSym` (zero-lag) | 20,283 | 2.47 MB | **71.9× RT** | `-360 / +360 ms` | `0.00e+00` |
| `tcn_realtime` | Causal Low-Latency Streaming | 27,347 | 1.26 MB | **96.4× RT** | `-720 / +30 ms` | `5.96e-08` |
| `tcn_bigru` | Offline TCN + Bottleneck BiGRU | 585,955 | 4.39 MB | **63.5× RT** | Utterance-wide | — |
| `tcn_b48` | High-Res `B=48` (`25c/bin`) | 20,283 | 3.10 MB | **56.5× RT** | `-360 / +360 ms` | — |
| `tcn_wide` | Wide `C=32` + 2-Win Phase | 31,955 | 2.58 MB | **54.8× RT** | `-360 / +360 ms` | — |

## Usage

### Offline Pitch & Confidence Estimation

```python
from hspe import HSPE

detector = HSPE("runs/final_offline/model.onnx", device="cpu")

# Continuous native 100 Hz (10 ms) pitch + calibrated confidence
res = detector.detect(audio, sample_rate=16000, fmin=50.0, fmax=2000.0)
timestamps = res.timestamps       # [T] seconds
pitch_hz = res.pitch_hz           # [T] continuous Hz
confidence = res.confidence       # [T] calibrated in [0, 1]
voiced_f0 = res.voiced_pitch(0.5) # [T] 0.0 where unvoiced

# Or get voicing-masked (f0, confidence) directly (at 100 Hz or any custom hop_size)
f0, conf = detector.predict(audio, sample_rate=16000, fmin=50.0, fmax=2000.0, threshold=0.5)
```

### Low-Latency Causal Streaming

```python
from hspe import HSPE

detector = HSPE("runs/final_realtime/model.onnx", device="cpu")
stream = detector.stream(fmin=50.0, fmax=2000.0)

for chunk in audio_chunks:
    res = stream.push(chunk, sample_rate=16000)
    # Emits finalized frames with bounded 40 ms lookahead
final = stream.flush()
```

## Training Data & Augmentation

Training uses a strictly disjoint multi-domain corpus (`~64 h` across speech, solo singing, extreme synthetic vocal registers, and instruments) with zero overlap against standard held-out evaluation corpora:

- **Speech & EGG:** `PTDB-TUG`, `MOCHA-TIMIT`, `CMUArctic`
- **Real Solo Singing (native `10 ms`, 4-way + waveform periodicity consensus):** `VocalSet` + `GTSinger` (20 singers, 9 languages, Soprano/Alto/Tenor/Bass, 6 vocal techniques)
- **Exact-F0 Synthetic Singing (`SynthSing`, native `10 ms`):** 3,000 mathematically exact F0 clips (`34–2070 Hz`) covering whistle register, bass/vocal fry, wide vibrato, breathy singing, missing-fundamental timbres, and WORLD formant resynthesis
- **Music & Instruments:** `MDBStemSynth`, `NSynth`
- **On-the-Fly Augmentations:** Exact resampling pitch-shift (`α ∈ [0.72, 1.42]`), full `2³` acoustic degradation matrix (`room`, `scene`, `mic`, `scene+room`, `room+mic`, `scene+mic`, `scene+room+mic`, `level`), fundamental-removal HPF, soft saturation, and MP3 codec degradation

## Development & Training Commands

```bash
# 1. Unit tests, signal-processing validation, and ONNX / CPU profiling
PYTHONPATH=. .venv/bin/python tests/test_hspe.py
.venv/bin/python scripts/validate_technology.py
.venv/bin/python scripts/verify_pipeline.py --cpu-only

# 2. Controlled ablation suite (TCN vs BiGRU, phase on/off, B=36 vs B=48, base vs full data)
bash scripts/run_ablation_and_train.sh ablation

# 3. Full offline model training + ONNX export
bash scripts/run_ablation_and_train.sh final_offline tcn_offline

# 4. Full causal low-latency streaming model training + ONNX export
bash scripts/run_ablation_and_train.sh final_realtime
```

See [docs/architecture.md](docs/architecture.md) for the complete algorithmic analysis and design rationale.
