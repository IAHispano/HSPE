# HSPE — Harmonic-Spectral Pitch Estimation

[![PyPI](https://img.shields.io/pypi/v/hspe?color=2563EB&logo=pypi&logoColor=white)](https://pypi.org/project/hspe/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-IAHispano%2FHSPE-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/IAHispano/HSPE)
[![Technical Paper](https://img.shields.io/badge/Paper-Technical%20PDF-1B4F72)](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-0E8A7D)](https://github.com/IAHispano/HSPE/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/IAHispano/HSPE)

HSPE estimates pitch and voicing confidence every 10 ms in a single voice or instrument. Both models run on a CPU with ONNX Runtime. Use **HSPE** for files and **HSPE-Fast** for live audio with 40 ms of lookahead.

## Long recordings in v2.1.0

A loud passage could suppress quiet speech elsewhere in a recording. The Offline ONNX file now applies the v2.0.1 rolling context and crossfade internally. It uses standard ONNX control flow (`Loop`), so check that your runtime supports this operator. The original PyTorch network still processes a single window.

Fast was fine-tuned with clipped recurrent activations. File and streaming inference now retain the same committed state across chunk boundaries. In a check of 39,312 frames from 50 MIR-1K clips, streaming and file inference agreed on every voicing decision at threshold 0.5. This measures consistency. Both paths can still make the same pitch error.

In the local 90-cell pitch-benchmark run, **Offline scored 0.8304** and **Fast scored 0.8156**. Offline matched the v2.0.1 hotfix. Fast fell by 0.18 percentage points, with a paired 95% interval spanning zero. In a separate minute-long test, Fast improved from 0.9252 to 0.9375 on quiet audio following a loud section.

The [release notes and checksums](paper/v2.1.0/README.md) document the new evaluation. The original experiments below describe **v2.0.0**. Its speed and accuracy figures apply to that release.

## Original v2.0.0 architecture

- **Simpler, ablated architecture with gain-invariant confidence:** Rebuilt from a stripped single-STFT baseline (`A0`) one mechanism at a time. Deleted temporal FiLM, bilinear `Resize` upsampling (replaced by learned 4× 1D PixelShuffle), absolute dBFS inputs, and all six hand-crafted spectral voicing heuristics from V1, and lowered the runtime silence floor from `1e-3` to `1e-5`. Across a `-40 dB` sweep on continuous harmonic signals above the `1e-7` numerical floor, exported ONNX predictions drift by `< 0.011 c / < 0.0001` conf offline (`< 0.015 c / < 0.0009` fast) instead of collapsing by `0.50–0.82` as in V1, closing V1's `3.50 pp` quiet-clip drop on `OSFGlottis` (`0.9516` identity vs `0.9516` level) and lifting Clean F1 to `0.9506` offline / `0.9502` fast (both above SwiftF0's `0.9486`).
- **Sub-millisecond all-band chirp alignment (`0.96 ms`) at zero inference cost:** Training offline HSPE from scratch with exact frame-center-preserving time-reversal KL regularization on clean audio ($\lambda_{\mathrm{sym}} = 0.50$) cuts maximum anechoic chirp lag more than `2×` below V1.1 (`2.00 ms` across 2 bands → **`0.96 ms`** across **all 3 bands**: `0.60 ms` bass `33–109 Hz`, `0.96 ms` mid `109–361 Hz`, `0.51 ms` high `361–1200 Hz`) while preserving reverberation accuracy (`room = 0.8671`, `scene+room+mic = 0.6984`).
- **Faster, more accurate stateful causal `HSPE-Fast`:** Extending causal peak-RMS memory to `1.28 s` (`stream_left_frames = 151`) and distilling from a frozen high-capacity V2 offline teacher raises `HSPE-Fast` by **`+0.61 pp`** (`[+0.25, +1.06]`) on `pitch-benchmark` (`0.8116 → 0.8177`), lifts zero-shot `MIR-1K` by **`+1.54 pp`** (`0.8775 → 0.8929`, `+2.45 pp` at `0 dB`), shrinks size to `0.96 MB`, and raises single-core CPU speed to **`277.2× RT`** with `0 / 39,312` streaming-versus-batch disagreements (`max_confidence_gap = 1.43×10⁻⁶`).

See [paper/v2.0.0/README.md](paper/v2.0.0/README.md) (release notes and verified SHA-256 checksums) and the [Technical Paper](paper/manuscript/hspe_paper.pdf) for full ablations, negative results, and per-corpus tables.

---

## v2.0.0 benchmark results (`pitch-benchmark` v2.1)

Evaluated locally across all **10 `pitch-benchmark` v2.1 corpora** (`APLAWD`, `AVID`, `Bach10Synth`, `FDA`, `KEELE`, `OSFGlottis`, `SVD`, `SpeechSynth`, `URMP`, `Vocadito`) and the full **`2³` acoustic degradation matrix** (`scene`, `room`, `mic` and all interactions; 90 matched cells per tracker, 0 failures, 20,000 paired bootstrap draws, idle single-core AMD Ryzen 5 5600 CPU throughput):

| Tracker | Pitch F1@50c ↑ [95% CI] | Def@0.5 ↑ | Voic. F1 ↑ | Clean ↑ | `room` ↑ | `s+r+m` ↑ | `<10c` ↑ | Oct↑/↓ (%) ↓ | Chirp Lag ↓ | 1-Core CPU ↑ | W–L–U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **HSPE (V2)** | **0.8295** [0.816, 0.842] | **0.8270** | **0.8768** | **0.9506** | **0.8671** | **0.6984** | **74.6%** | **0.21 / 0.08** | **0.96 ms** (3/3) | 62.0 ± 0.7× | **11–0–0** |
| **HSPE-Fast (V2)** | **0.8177** [0.805, 0.830] | 0.8152 | 0.8613 | 0.9502 | 0.8656 | 0.6788 | 71.9% | 0.32 / 0.16 | 9.02 ms (2/3) | **277.2 ± 0.5×** | **10–1–0** |
| AstraF0 | 0.7846 [0.768, 0.801] | 0.7686 | 0.8408 | 0.9436 | 0.7908 | 0.6286 | 69.8% | 0.26 / 0.16 | 0.72 ms (2/3) | 320.0 ± 1.9× | 8–2–1 |
| SwiftF0 | 0.7810 [0.768, 0.795] | 0.7810 | 0.8441 | 0.9486 | 0.7840 | 0.6275 | 67.7% | 0.34 / 0.42 | 0.92 ms (2/3) | 151.7 ± 0.4× | 7–2–2 |
| RMVPE | 0.7680 [0.752, 0.783] | 0.7664 | 0.8371 | 0.9430 | 0.7864 | 0.5913 | 68.5% | 0.76 / 0.52 | 0.30 ms (2/3) | 11.8 ± 0.2× | 7–3–1 |
| FCPE | 0.7280 [0.712, 0.742] | 0.7244 | 0.8123 | 0.9347 | 0.7437 | 0.5128 | 66.0% | 0.73 / 1.02 | 1.34 ms (2/3) | 33.0 ± 0.3× | 6–5–0 |
| PESTO | 0.6804 [0.663, 0.697] | 0.6535 | 0.8504 | 0.8679 | 0.6739 | 0.4854 | 38.3% | 3.39 / 0.80 | 2.34 ms (2/3) | 14.4 ± 0.0× | 5–6–0 |
| SHS | 0.6572 [0.640, 0.672] | 0.6506 | 0.7727 | 0.8943 | 0.6748 | 0.4540 | 58.7% | 1.43 / 1.65 | 0.41 ms | **860.8 ± 26.6×** | 3–7–1 |
| Praat | 0.6506 [0.634, 0.667] | 0.6517 | 0.8146 | 0.9249 | 0.7056 | 0.4159 | 57.1% | 0.40 / 4.47 | **0.01 ms** | 452.0 ± 1.8× | 3–7–1 |
| Harvest | 0.5999 [0.584, 0.614] | 0.5999 | 0.7817 | 0.8261 | 0.6113 | 0.4037 | 56.2% | 0.64 / 0.68 | 0.21 ms | 9.4 ± 0.1× | 2–9–0 |
| DIO | 0.5599 [0.541, 0.577] | 0.5590 | 0.7097 | 0.8804 | 0.6366 | 0.2882 | 53.5% | 1.67 / 1.07 | 0.05 ms | 121.0 ± 4.9× | 1–10–0 |
| pYIN | 0.5063 [0.482, 0.525] | 0.3309 | 0.6558 | 0.6784 | 0.6048 | 0.3360 | 52.2% | 0.53 / 1.77 | 0.80 ms | 42.3 ± 1.1× | 0–11–0 |
| *HSPE V1.1 (prior)* | *0.8247 [0.811, 0.837]* | *0.8219* | *0.8677* | *0.9421* | *0.8664* | *0.6962* | *75.6%* | *0.28 / 0.06* | *2.00 ms (2/3)* | *65.4×* | *—* |
| *HSPE-Fast V1.1 (prior)* | *0.8116 [0.798, 0.824]* | *0.8116* | *0.8559* | *0.9473* | *0.8563* | *0.6668* | *71.6%* | *0.36 / 0.11* | *9.31 ms (2/3)* | *268.0×* | *—* |

- **Evaluation transparency:** HSPE trains on the official `pitch-benchmark` train corpora (`PTDB`, `MOCHA`, `CMUArctic`, `MDBStemSynth`, `NSynth`) and train degradation pools (`LibriSpeech`, `TAU2019`, `MUSDB18`, `simulated_rirs`) plus three singing corpora (`VocalSet`, `GTSinger`, `SynthSing`), strictly disjoint from all 10 evaluation corpora and evaluation pools (`0 / 3,395` decoded FLAC MD5 matches). Because our training degradations match `pitch-benchmark`'s taxonomy (apples-to-apples with SwiftF0), we also report default $\theta = 0.50$ scores and zero-shot transfer on 1,000 MIR-1K clips below.

![Speed–Accuracy Pareto and Acoustic Robustness](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/fig3_pareto_and_conditions.png)

---

## v2.0.0 Controlled Ablations & Zero-Shot Singing Transfer (MIR-1K)

Starting from a minimal single-STFT baseline (`A0`, weight-tied symmetric BiGRU, minimal gain-invariant confidence head) on identical singer-disjoint splits and seed `137`:

- **+ Exact harmonic–valley slicing (`A0 → A1`):** **`+0.72 pp`** (`[+0.25, +1.17]`) while shrinking parameters **16%** (`543k → 456k`) and speeding up single-core CPU inference **23%** (`114.1× → 139.8× RT`).
- **+ Rotated phase coherence / IFD (`A1 → A2`):** `+0.26 pp` on `pitch-benchmark` and **`+1.10 pp`** on zero-shot `MIR-1K` (`0.8999 → 0.9110`) for `160` parameters.
- **+ Unconstrained asymmetric BiGRU on pitch (`A2 → C1`):** **`+1.03 pp`** (`[+0.45, +1.44]`, `+1.51 pp` `room`, `+2.29 pp` `scene+room+mic`), confirming directional pitch recurrence drives reverberation tolerance.
- **+ 3-STFT, `C=24`, clean-only time-reversal KL (`C1 → HSPE V2`):** **`+0.46 pp`** (`[+0.10, +0.96]`), **`+1.32 pp`** on `MIR-1K`, and cuts anechoic chirp lag from `2.73 ms` down to **`0.96 ms`** across all three bands (`0.60 / 0.96 / 0.51 ms`).

![Controlled Ablation Ladder and Reverberation vs Chirp Lag](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/fig2_ablation_and_lag.png)

Evaluated zero-shot across all **1,000 MIR-1K clips** (19 unseen singers, frozen default $\theta = 0.50$, 5,000 bootstrap draws):

| Tracker | Exposure | Clean ↑ | +10 dB ↑ | +5 dB ↑ | 0 dB ↑ | Macro F1@50c ↑ [95% CI] | Voic. F1 ↑ | RPA@10c ↑ | Oct % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HSPE (V2)** | Zero-shot (60 h) | 0.9549 | **0.9421** | **0.9218** | **0.8748** | **0.9234** [0.920, 0.926] | **0.9523** | **0.5671** | 0.19% |
| HSPE V1.1 | Zero-shot (60 h) | 0.9527 | 0.9332 | 0.9109 | 0.8607 | 0.9144 [0.911, 0.917] | 0.9451 | 0.5598 | **0.16%** |
| **HSPE-Fast (V2)** | Zero-shot (60 h) | 0.9397 | 0.9213 | 0.8900 | 0.8206 | 0.8929 [0.888, 0.897] | 0.9254 | 0.5278 | 0.24% |
| HSPE-Fast V1.1 | Zero-shot (60 h) | 0.9351 | 0.9072 | 0.8715 | 0.7961 | 0.8775 [0.873, 0.882] | 0.9191 | 0.5179 | 0.29% |
| SwiftF0 | Zero-shot | 0.9366 | 0.8736 | 0.8184 | 0.7116 | 0.8350 [0.830, 0.840] | 0.9005 | 0.4853 | 1.11% |
| FCPE | Zero-shot | **0.9780** | 0.8818 | 0.7899 | 0.6029 | 0.8132 [0.808, 0.818] | 0.8640 | 0.5187 | 1.76% |
| Harvest | Zero-shot (DSP) | 0.8167 | 0.6952 | 0.5438 | 0.3232 | 0.5947 [0.588, 0.602] | 0.8243 | 0.3659 | 3.04% |
| Praat | Zero-shot (DSP) | 0.9575 | 0.5683 | 0.3456 | 0.1858 | 0.5143 [0.507, 0.522] | 0.8703 | 0.3437 | 13.76% |
| RMVPE* | In-domain (MIR-1K) | 0.9646 | 0.9669 | 0.9546 | 0.9158 | 0.9505 [0.949, 0.952] | 0.9616 | 0.6081 | 0.11% |
| AstraF0* | 5,000 h + RMVPE ens. | 0.9754 | 0.9682 | 0.9514 | 0.8997 | 0.9487 [0.947, 0.951] | 0.9602 | 0.6272 | 0.13% |
| PESTO* | In-domain (MIR-1K) | 0.9579 | 0.8428 | 0.7765 | 0.6613 | 0.8096 [0.806, 0.814] | 0.8826 | 0.3967 | 1.98% |

*In-domain MIR-1K (RMVPE, PESTO) or 5,000 h RMVPE-inclusive ensemble (AstraF0).

![MIR-1K Zero-Shot Singing Transfer and Subharmonic Roughness](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/fig4_mir1k_and_roughness.png)

---

## v2.0.0 Architecture Overview

![HSPE V2 Architecture](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/fig1_architecture.png)

1. **Gain-Invariant Multi-Resolution Complex STFT (`30, 60, 120 ms` offline; single `60 ms` fast):** Exact integer multiples of `hop = 160` exported via factored Cooley–Tukey DFT matrix multiplies, per-frame RMS log-magnitude normalization, and `1e-5` (`-100 dBFS`) silence gating.
2. **Zero-Multiply Harmonic–Valley Slicing (`B = 36` offline / `B = 24` fast):** Contiguous integer bin slices across subharmonics (`0.5`), fundamental (`1.0`), inter-harmonic valleys (`1.5, 2.5`), and overtones (`2..8`) fold harmonic energy onto the 6-octave pitch grid (`32.7–2134 Hz`), cutting parameters and latency simultaneously.
3. **Shift-Equivariant Phase Coherence & IFD (`60 ms` window):** Magnitude-normalized rotated cross-spectrum strictly bounded in `[-1, 1]` with zero `atan2` ops (`+160` parameters).
4. **Simplified Full-Resolution Backbone + Learned PixelShuffle:** Five factorized harmo-temporal depthwise blocks (`C = 24`, octave dilation `d_f = 36` on blocks 2 and 5, zero FiLM) into a `4×`-compressed `2L-128` BiGRU (offline) or stateful `1L-64` causal GRU (`HSPE-Fast`, `40 ms` lookahead, `9/9` `Pad→Conv` fused), unpacked by learned 1D PixelShuffle (zero bilinear `Resize`).
5. **3-Bin Local Log-Hz Pitch Decode & Minimal Confidence Head:** Local `±1` bin softmax around the argmax prevents inter-octave midpoint bias. Confidence reads only probability-weighted feature attention, negative entropy, three scale-invariant log-RMS contrasts (`1.28 s` causal peak-RMS in Fast), and a linear projection of the GRU state, calibrated via held-out BFGS Platt scaling.

---

## Quick Start

### Installation

```bash
# Lightweight standalone ONNX inference (zero PyTorch required)
pip install hspe

# Optional: training, ONNX export, and dataset curation dependencies
pip install "hspe[train]"
```

### Python API — Offline Pitch & Confidence

```python
from hspe import HSPE

# Automatically downloads & caches v2.1.0/hspe_offline.onnx from Hugging Face (IAHispano/HSPE)
detector = HSPE.from_pretrained("offline", device="cpu")  # or HSPE("path/to/model.onnx")

res = detector.detect(audio, sample_rate=16000, fmin=50.0, fmax=2000.0)
timestamps = res.timestamps       # [T] seconds (10 ms step)
pitch_hz = res.pitch_hz           # [T] continuous Hz
confidence = res.confidence       # [T] calibrated confidence in [0, 1]
voiced_f0 = res.voiced_pitch(0.5) # [T] 0.0 where unvoiced

# Or voicing-masked (f0, confidence) at 100 Hz or any custom hop_size
f0, conf = detector.predict(audio, sample_rate=16000, fmin=50.0, fmax=2000.0, threshold=0.5)
```

### Python API — Stateful Causal Streaming (`HSPE-Fast`, `40 ms` lookahead)

```python
from hspe import HSPE

detector = HSPE.from_pretrained("fast", device="cpu")
stream = detector.stream(fmin=50.0, fmax=2000.0)

for chunk in audio_chunks:
    res = stream.push(chunk, sample_rate=16000)
final = stream.flush()
```

Use one `HSPEStream` per audio source and keep the sample rate fixed until `flush()`, which returns the lookahead tail and resets all stream and `soxr` resampler state. Direct ONNX Runtime batch consumers should request `["pitch", "confidence"]` by name; the exported Fast graph also exposes an optional `history` input (`[1, committed, 64]`, empty default for batch calls) and a `states` output (`[1, frames, 64]`), with custom metadata `stream_left_frames = 151`.

### Command-Line Interface

```bash
hspe input.wav --out pitch.csv                # Offline HSPE V2 (auto-downloaded)
hspe input.wav --model fast --out pitch.csv   # Causal streaming HSPE-Fast V2
# Supports .csv, .npy, .npz, and .json outputs (--fmin, --fmax, --threshold, --hop, --device, --threads)
```

---

## Training, Verification & Reproduction

```bash
# 1. Download the four release files into paper/v2.1.0 and run both long-recording tests
hf download IAHispano/HSPE --include "v2.1.0/*.onnx" "v2.1.0/*.pt" --local-dir paper
HSPE_TEST_OFFLINE=paper/v2.1.0/hspe_offline.onnx \
HSPE_TEST_FAST=paper/v2.1.0/hspe_fast.onnx python -m pytest tests -v

# 2. Verify SHA-256 digests of v2.1.0 release artifacts
(cd paper/v2.1.0 && sha256sum -c SHA256SUMS)

# 3. Reproduce the original v2.0.0 experiments below. Train HSPE (V2 Offline, 65 epochs, clean-audio time-reversal KL)
PYTHONPATH=. .venv/bin/python -m hspe.train \
    --preset v2_clean_flagship --out runs/v2_clean_flagship --seed 137 \
    --split-file paper/release/splits_singer_disjoint.json --eval-seed 42 \
    --epochs 65 --warmup-epochs 5 --decay-frac 0.35 --swa-tail 0.20 \
    --epoch-samples 12000 --batch-size 16 --chunk-seconds 1.8 --lr 1.5e-3 --weight-decay 1.5e-4 \
    --soft-f1-weight 0.20 --clean-rev-prob 0.50 --clean-sym-weight 0.50 \
    --subharm-prob 0.12 --period3-share 0.65 --subharm-min-f0-k2 270 --subharm-min-f0-k3 280 \
    --singing-musdb-prob 0.18 --gain-swell-prob 0.20

# 4. Train HSPE-Fast (V2 Causal, 100 epochs, teacher-distilled + cold-start)
PYTHONPATH=. .venv/bin/python -m hspe.train \
    --preset hspe_v2_fast --out runs/hspe_v2_fast --seed 137 \
    --split-file paper/release/splits_singer_disjoint.json --eval-seed 42 \
    --epochs 100 --warmup-epochs 5 --decay-frac 0.35 --swa-tail 0.20 \
    --epoch-samples 12000 --batch-size 16 --lr 1.8e-3 --weight-decay 1.0e-4 \
    --cold-start-prob 0.25 --soft-f1-weight 0.20 \
    --clean-teacher runs/v2_research/hspe_v2_offline_75ep/weights.pt --teacher-weight 0.35 \
    --subharm-prob 0.12 --period3-share 0.65 --subharm-min-f0-k2 275 --subharm-min-f0-k3 280 \
    --singing-musdb-prob 0.22 --gain-swell-prob 0.20

# 5. Export verified self-contained ONNX graph
PYTHONPATH=. .venv/bin/python -m hspe.export_onnx \
    --weights runs/v2_clean_flagship/weights.pt --out paper/v2.0.0/hspe_offline.onnx
```

## Paper & Release Artifacts (`paper/`)

- [Technical Paper (PDF)](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf) & [LaTeX Source](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.tex)
- [V2.0.0 Release Notes & Checksums](https://github.com/IAHispano/HSPE/blob/main/paper/v2.0.0/README.md)
- [Pretrained Weights on Hugging Face (`IAHispano/HSPE`)](https://huggingface.co/IAHispano/HSPE)
- [Model Card & Limitations](https://github.com/IAHispano/HSPE/blob/main/paper/MODEL_CARD.md)

## License & Citation

- **Source code (`hspe/`, `scripts/`, `tests/`):** [MIT License](https://github.com/IAHispano/HSPE/blob/main/LICENSE).
- **Pretrained weights (`hspe_offline.{onnx,pt}`, `hspe_fast.{onnx,pt}`):** Released for research and non-commercial evaluation on [Hugging Face](https://huggingface.co/IAHispano/HSPE); see [paper/MODEL_CARD.md](https://github.com/IAHispano/HSPE/blob/main/paper/MODEL_CARD.md) for dataset provenance and licensing notes.

```bibtex
@misc{aznar2026hspe,
  author       = {Pascal Aznar},
  title        = {{HSPE}: Harmonic--Spectral Pitch Estimation for Degraded Audio and Streaming},
  howpublished = {\url{https://github.com/IAHispano/HSPE}},
  year         = {2026}
}
```
