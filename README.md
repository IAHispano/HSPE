# HSPE — Harmonic-Spectral Pitch Estimation

[![PyPI](https://img.shields.io/pypi/v/hspe?color=2563EB&logo=pypi&logoColor=white)](https://pypi.org/project/hspe/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-IAHispano%2FHSPE-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/IAHispano/HSPE)
[![Technical Paper](https://img.shields.io/badge/Paper-5--Page%20PDF-1B4F72)](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-0E8A7D)](https://github.com/IAHispano/HSPE/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/IAHispano/HSPE)

**HSPE** is a standalone, open-source, high-precision neural fundamental frequency (F0) and voicing-confidence estimator running natively at **100 Hz (`hop = 160` @ `16 kHz` = `10 ms`)** across six full octaves (**`32.7–2134 Hz`**, C1–C7+). Both the flagship offline model (**HSPE**, `4.49 MB` ONNX) and the strictly causal low-latency streaming model (**HSPE-Fast**, `0.97 MB` ONNX, `40 ms` lookahead) export as self-contained float32 ONNX graphs requiring only `numpy` and `onnxruntime` for inference. Pretrained weights are hosted on [Hugging Face (`IAHispano/HSPE`)](https://huggingface.co/IAHispano/HSPE).

---

## HSPE 1.1.0

- **Subharmonic roughness robustness:** Rough or raspy vocals with faint period-2 (`f0/2`) or period-3 (`f0/3`) subharmonics can pull pitch trackers down by an octave or twelfth. Both models are fine-tuned with phase-locked period-2/3 vocal-roughness modulation (`f0/3` high-note error `72.09% → 0.00%` offline, `48.01% → 1.41%` Fast on simulated MIR-1K roughness; `pitch-benchmark` v2.1 `0.8247` / `0.8116` and MIR-1K `0.9144` / `0.8775`, with worst chirp lag improved to `2.00` / `9.31 ms`). On held-out natural singing validation clips, `Pharyngeal` (`0.996` / `0.995`) and `lip_trill` (`0.964` / `0.960`) hold steady while VocalSet `vocal_fry` trades `-0.85` / `-1.35 pp` (`0.979 → 0.971` / `0.976 → 0.962`).
- **Stateful causal streaming parity (`HSPE-Fast`):** `hspe_fast.onnx` now carries committed GRU activations across chunk trims and >30 s windows (`history` overridable initializer + `states` output, `stream_left_frames = 63`), keeping `40 ms` lookahead and `0.97 MB` size while eliminating live voicing mismatches (`22 → 0` on 10 ms chunks at `2.63 ms` median / `2.68 ms` p95 on 1 CPU core; `0 / 39,312` irregular-chunk disagreements across 50 MIR-1K vocals, max confidence gap `1.25×10⁻⁶`). `HSPEStream` also retains `soxr` resampling filter state until `flush()`.
- **Versioned weights & backwards compatibility:** Install with `pip install -U hspe`. Built-in aliases download from [`v1.1.0/` on Hugging Face](https://huggingface.co/IAHispano/HSPE/tree/main/v1.1.0); explicit local paths continue using your chosen file, and root `v1.0.0` weights remain untouched for older clients.

See [paper/v1.1.0/README.md](paper/v1.1.0/README.md) (full metrics, natural-vocal checks, streaming parity, and checksums) and Appendix A of the [5-page paper](paper/manuscript/hspe_paper.pdf). The full 12-tracker tables and figures below document **v1.0.0**.

## Original v1.0.0 results (`pitch-benchmark` v2.1)

Evaluated locally across all **10 `pitch-benchmark` v2.1 corpora** (`APLAWD`, `AVID`, `Bach10Synth`, `FDA`, `KEELE`, `OSFGlottis`, `SVD`, `SpeechSynth`, `URMP`, `Vocadito`) and the full **`2³` acoustic degradation matrix** (`scene`, `room`, `mic` and all interactions; 90 matched cells per tracker, 0 failures, 20,000 paired clip bootstrap draws, single-core pinned idle CPU throughput on AMD Ryzen 5 5600):

| Tracker | Pitch F1@50c ↑ [95% CI] | Voicing F1 ↑ | Clean F1 ↑ | `room` ↑ | `scene+room+mic` ↑ | `<10c` ↑ | `<50c` ↑ | Oct↑ / Oct↓ ↓ | Chirp Lag (ms) ↓ | 1-Core CPU ×RT ↑ | Dominance (W–L–U) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **HSPE** | **0.826** [0.812, 0.838] | **0.868** | 0.945 | **0.869** | **0.698** | **75.5%** | **93.8%** | **0.20 / 0.11%** | 2.43 | 65.7 ± 0.5 | **11–0–0** |
| **HSPE-Fast** | **0.810** [0.797, 0.822] | **0.857** | 0.947 | **0.857** | **0.666** | 71.5% | 92.8% | 0.25 / 0.23% | 10.23 | **270.6 ± 2.2** | **10–1–0** |
| AstraF0 | 0.785 [0.768, 0.801] | 0.841 | 0.944 | 0.791 | 0.629 | 69.8% | 91.7% | 0.26 / 0.16% | 0.72 | 320.0 ± 1.9 | 7–2–2 |
| SwiftF0 | 0.781 [0.768, 0.795] | 0.844 | **0.949** | 0.784 | 0.628 | 67.7% | 91.4% | 0.34 / 0.42% | 0.92 | 151.7 ± 0.4 | 7–2–2 |
| RMVPE | 0.768 [0.752, 0.783] | 0.837 | 0.943 | 0.786 | 0.591 | 68.5% | 89.8% | 0.76 / 0.52% | 0.30 | 11.8 ± 0.2 | 7–2–2 |
| FCPE | 0.728 [0.712, 0.742] | 0.812 | 0.935 | 0.744 | 0.513 | 66.0% | 89.3% | 0.73 / 1.02% | 1.34 | 33.0 ± 0.3 | 6–5–0 |
| PESTO | 0.680 [0.663, 0.697] | 0.850 | 0.868 | 0.674 | 0.485 | 38.3% | 81.5% | 3.39 / 0.80% | 2.34 | 14.4 ± 0.0 | 5–6–0 |
| SHS | 0.657 [0.640, 0.672] | 0.773 | 0.894 | 0.675 | 0.454 | 58.7% | 85.9% | 1.43 / 1.65% | 0.41 | **860.8 ± 26.6** | 3–7–1 |
| Praat | 0.651 [0.634, 0.667] | 0.815 | 0.925 | 0.706 | 0.416 | 57.1% | 78.0% | 0.40 / 4.47% | **0.01** | 452.0 ± 1.8 | 3–7–1 |
| Harvest | 0.600 [0.584, 0.614] | 0.782 | 0.826 | 0.611 | 0.404 | 56.2% | 81.0% | 0.64 / 0.68% | 0.21 | 9.4 ± 0.1 | 2–9–0 |
| DIO | 0.560 [0.541, 0.577] | 0.710 | 0.880 | 0.637 | 0.288 | 53.5% | 79.5% | 1.67 / 1.07% | 0.05 | 121.0 ± 4.9 | 1–10–0 |
| pYIN | 0.506 [0.482, 0.525] | 0.656 | 0.678 | 0.605 | 0.336 | 52.2% | 82.4% | 0.53 / 1.77% | 0.80 | 42.3 ± 1.1 | 0–11–0 |

- **#1 Offline (`11–0–0` unanimous dominance):** **HSPE** (`586k` params, `4.49 MB` ONNX) outperforms AstraF0 by **`+4.12 pp`** (`[+2.83, +5.36]`, with `1.84×` fewer params and `~83×` less training audio), SwiftF0 by **`+4.48 pp`** (`[+3.52, +5.26]`), RMVPE by **`+5.77 pp`** (`[+4.61, +7.00]`), and FCPE by **`+9.78 pp`**, with **`75.5%`** `<10c` precision and **`0.20% / 0.11%`** octave errors at **`65.7× RT`** (`5.6×` faster than RMVPE). Without benchmark threshold tuning (default θ = 0.50), HSPE scores **`0.8218`**.
- **#2 Strictly Causal Live (`10–1–0` dominance, `270.6× RT`):** **HSPE-Fast** (`123k` params, `0.97 MB` ONNX, `40 ms` bounded lookahead, `9/9` causal `Pad→Conv` fused bit-identically into AVX2 `Conv2d_nchwc`) beats every non-HSPE tracker—including **AstraF0 (`+2.54 pp`, `74×` lower latency)**, **SwiftF0 (`+2.90 pp` at `1.78×` higher CPU speed)**, and **RMVPE (`+4.20 pp` at `23×` higher CPU speed)**—with **`0.8099`** F1 out of the box at default θ = 0.50. On real human singing (MIR-1K), its timing alignment is `+3.87 ms` vs Praat (`+1.06 ms` past offline HSPE); we report its un-gamed `+10.23 ms` anechoic chirp overshoot transparently without probe-chirp training.
- **Evaluation transparency:** HSPE trains on the official `pitch-benchmark` **train** corpora (`PTDB`, `MOCHA`, `CMUArctic`, `MDBStemSynth`, `NSynth`) and **train** augmentation pools (`LibriSpeech`, `TAU2019`, `MUSDB18`, `simulated_rirs`) plus 3 independent singing corpora (`VocalSet`, `GTSinger`, `SynthSing`), strictly disjoint from all 10 eval corpora and eval degradation pools (`DEMAND`, `AISHELL-3`, `MIR-1K`, `OpenAIR`, `real_rirs`; `0 / 3,395` FLAC MD5 matches). Because our degradation pipeline follows `pitch-benchmark`'s official `scene`/`room`/`mic`/`level` training taxonomy (apples-to-apples with SwiftF0), comparisons against trackers trained outside that protocol benefit from matched degradation coverage on `pitch-benchmark` — we therefore also verify zero-shot generalization independently on 1,000 MIR-1K clips below.
- **Controlled 6-run architecture validation:** Across 3 paired seeds (`42, 137, 2026`) on strictly singer-disjoint splits ([paper/release/DECISION.md](https://github.com/IAHispano/HSPE/blob/main/paper/release/DECISION.md)), `tcn_bigru` outperformed time-symmetrized `tcn_bigru_sym` on all 3 seeds (`+0.549 pp`, 95% CI `[+0.325, +0.819] pp`) due to causal room-decay modeling.

![Speed–Accuracy Pareto Frontier](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/pareto_speed_accuracy.png)

![Acoustic Condition Robustness](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/condition_robustness.png)

---

## Original v1.0.0 singing evaluation (MIR-1K, 1,000 Clips, 19 Singers)

Evaluated across all 1,000 MIR-1K clips (19 unseen singers) under clean isolated vocals and `+10, +5, 0 dB` karaoke accompaniment mixtures at frozen default thresholds (θ = 0.50 for HSPE and HSPE-Fast; 5,000 paired bootstrap draws):

| Tracker | Exposure | Clean ↑ | +10 dB ↑ | +5 dB ↑ | 0 dB ↑ | Macro F1@50c ↑ [95% CI] | Voicing F1 ↑ | RPA@50c ↑ | Oct % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HSPE** | Zero-shot (60 h) | 0.9517 | **0.9328** | **0.9102** | **0.8614** | **0.9140** [0.9109, 0.9170] | **0.9440** | **0.9383** | **0.23%** |
| **HSPE-Fast** | Zero-shot (60 h) | 0.9344 | 0.9074 | 0.8713 | 0.7915 | 0.8761 [0.8715, 0.8804] | 0.9167 | 0.9162 | 0.38% |
| SwiftF0 | Zero-shot | 0.9366 | 0.8736 | 0.8184 | 0.7116 | 0.8350 [0.8303, 0.8397] | 0.9005 | 0.8820 | 1.11% |
| FCPE | Zero-shot | **0.9780** | 0.8818 | 0.7899 | 0.6029 | 0.8132 [0.8081, 0.8181] | 0.8640 | 0.8756 | 1.76% |
| Harvest | Zero-shot (DSP) | 0.8167 | 0.6952 | 0.5438 | 0.3232 | 0.5947 [0.5879, 0.6018] | 0.8243 | 0.6602 | 3.04% |
| Praat | Zero-shot (DSP) | 0.9575 | 0.5683 | 0.3456 | 0.1858 | 0.5143 [0.5068, 0.5216] | 0.8703 | 0.5471 | 13.76% |
| RMVPE* | In-domain (MIR-1K) | 0.9646 | 0.9669 | 0.9546 | 0.9158 | 0.9505 [0.9486, 0.9523] | 0.9616 | 0.9684 | 0.11% |
| AstraF0* | 5kh + RMVPE ens. | 0.9754 | 0.9682 | 0.9514 | 0.8997 | 0.9487 [0.9466, 0.9507] | 0.9602 | 0.9677 | 0.13% |
| PESTO* | In-domain (MIR-1K) | 0.9579 | 0.8428 | 0.7765 | 0.6613 | 0.8096 [0.8057, 0.8136] | 0.8826 | 0.9076 | 1.98% |

*Trained directly on MIR-1K (`PESTO` uses `mir-1k_g7`). *Trained on 5,000 h of real-world music/vocal mixtures pseudo-labeled with a 7-tracker ensemble including RMVPE.

![MIR-1K Independent Confirmation](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/mir1k_confirmation.png)

---

## Architecture Overview

![HSPE Architecture](https://raw.githubusercontent.com/IAHispano/HSPE/main/paper/figures/fig_hspe_architecture.png)

1. **Native `100 Hz` (`hop = 160` @ `16 kHz` = `10 ms`) Grid** — Centered STFT frames covering 6 full octaves (`32.7–2134 Hz`) in a single pass without high-register octave folding.
2. **Exact-Multiple Multi-Resolution Complex STFT (`480, 960, 1920` = `30, 60, 120 ms` offline; single `960` = `60 ms` fast)** — Integer multiples of `hop = 160` eliminate `Gather` overhead during ONNX framing via zero-scatter `Reshape + Concat` and 2-stage Cooley-Tukey factored DFT.
3. **Gain-Invariant RMS-Normalized Log-Magnitude + Shift-Equivariant Phase Coherence / IFD** — Per-frame RMS-normalized log-magnitude paired with rotated adjacent cross-spectrum (`conj(S[t-1]) · S[t] · exp(-i 2π f_r H / sr)`, zero `atan2` ops) provides sub-bin instantaneous frequency resolution (`<10c` vibrato) and separates phase-coherent harmonics from noise and reverberation (`+1.53 pp` ablation gain).
4. **Exact-Slice Harmonic & Inter-Harmonic Valley Stacking (`B = 36` offline / `B = 24` fast)** — Contiguous slicing over subharmonics (`0.5`), fundamental (`1.0`), inter-harmonic valleys (`1.5, 2.5`), and overtones (`2..8`) collapses octave errors while restricting backbone compute to the 6-octave pitch grid.
5. **NCHWc-ReLU Harmo-Temporal TCN + Frequency-Subsampled Recurrent Context** — Multi-scale dilated temporal convolutions with mid-backbone Temporal FiLM and either a `2×96` BiGRU (**HSPE**, `65.7× RT`) or a `9/9` `Pad→Conv`-fused `1×64` strictly causal GRU (**HSPE-Fast**, `40 ms` lookahead) trained with `35%` cold-start utterances and cross-B clean-teacher distillation.
6. **Distribution-Aware Multi-Cue Confidence Head** — Combines pitch-distribution attention features, entropy, peak margin, octave/fifth competition, spectral flatness, energy-weighted phase coherence, and multi-band loudness into a Platt-calibrated correctness score (`Pr(voiced ∧ |err| ≤ 50c)`) plus an auxiliary voicing head.

See [paper/MODEL_CARD.md](https://github.com/IAHispano/HSPE/blob/main/paper/MODEL_CARD.md) and the [5-Page Technical Paper](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf) for complete details, limitations, and split audits.

---

## Quick Start

### Installation

```bash
# Lightweight standalone ONNX inference (zero PyTorch required)
pip install hspe

# Optional: full training, ONNX export, and dataset curation dependencies
pip install "hspe[train]"
```

### Python API — Offline Pitch & Confidence (Zero PyTorch required)

```python
from hspe import HSPE

# Automatically downloads & caches hspe_offline.onnx from Hugging Face (IAHispano/HSPE)
detector = HSPE.from_pretrained("offline", device="cpu")  # or HSPE("path/to/model.onnx")

# Continuous native 100 Hz (10 ms) pitch + calibrated confidence
res = detector.detect(audio, sample_rate=16000, fmin=50.0, fmax=2000.0)
timestamps = res.timestamps       # [T] seconds
pitch_hz = res.pitch_hz           # [T] continuous Hz
confidence = res.confidence       # [T] calibrated confidence in [0, 1]
voiced_f0 = res.voiced_pitch(0.5) # [T] 0.0 where unvoiced

# Or directly extract voicing-masked (f0, confidence) at 100 Hz or any custom hop_size
f0, conf = detector.predict(audio, sample_rate=16000, fmin=50.0, fmax=2000.0, threshold=0.5)
```

### Python API — Low-Latency Causal Streaming (`HSPE-Fast`, `40 ms` lookahead)

```python
from hspe import HSPE

detector = HSPE.from_pretrained("fast", device="cpu")
stream = detector.stream(fmin=50.0, fmax=2000.0)

for chunk in audio_chunks:
    res = stream.push(chunk, sample_rate=16000)
final = stream.flush()
```

Fast v1.1 carries recurrent state between chunks. Use one stream per source and keep the sample rate fixed until `flush()`, which returns the tail and resets the stream. The model requires 40 ms of lookahead at 16 kHz. Resampling and audio devices can add buffering. Older ONNX files still work but cannot retain recurrent state across buffer trims.

For direct ONNX Runtime use, request `["pitch", "confidence"]` by name. The new Fast graph also returns `states`. Its optional `history` input defaults to an empty sequence for batch inference. Both state tensors have shape `[1, frames, 64]`. When streaming, keep the states for the retained, already emitted audio prefix only. The Python stream handles this automatically.

To verify a trained Fast export locally, set `HSPE_TEST_FAST` to its path when running pytest. To compare streaming and batch on a directory of mono or right-channel vocal WAV files, run `python -m scripts.validate_stream model.onnx path/to/wavs --out parity.json`.

### Command-Line Interface

```bash
hspe input.wav --out pitch.csv                # Flagship offline model (auto-downloaded)
hspe input.wav --model fast --out pitch.csv   # Causal streaming HSPE-Fast
# Supports .csv, .npy, .npz, and .json outputs (--fmin, --fmax, --threshold, --hop, --device, --threads)
```

---

## Training, Evaluation & Reproduction

```bash
# 1. Run full unit & release interface tests (CPU-only)
PYTHONPATH=. .venv/bin/python tests/test_hspe.py
PYTHONPATH=. .venv/bin/python -m unittest tests.test_release -v

# 2. Verify cryptographic digests of packaged release artifacts
(cd paper/release && sha256sum -c SHA256SUMS)

# 3. Train flagship offline model on the audited singer-disjoint split
PYTHONPATH=. .venv/bin/python -m hspe.train \
    --preset tcn_bigru --out runs/final_offline_65ep --seed 137 \
    --split-file paper/release/splits_singer_disjoint.json --eval-seed 42 \
    --epochs 65 --epoch-samples 12000 --batch-size 16 --workers 4 \
    --validate-every 10 --resume --keep-epoch-ckpts

# 4. Train causal HSPE-Fast model (with cross-B teacher distillation + cold-start)
PYTHONPATH=. .venv/bin/python -m hspe.train \
    --preset tcn_fast --out runs/final_realtime_v2 --seed 42 \
    --split-file paper/release/splits_singer_disjoint.json --eval-seed 42 \
    --clean-teacher runs/final_offline_65ep/weights.pt --teacher-weight 0.35 \
    --cold-start-prob 0.35 --lr 0.002 --epochs 50 --epoch-samples 12000 \
    --batch-size 16 --workers 2 --validate-every 10 --resume --keep-epoch-ckpts

# 5. Export verified self-contained ONNX graph (automatically folds causal Pads into Conv)
PYTHONPATH=. .venv/bin/python -m hspe.export_onnx \
    --weights runs/final_offline_65ep/weights.pt --out paper/release/hspe_offline.onnx
```

## Paper & Release Artifacts (`paper/`)
- [5-Page Technical Paper (PDF)](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf) & [LaTeX Source](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.tex)
- [Pretrained Weights on Hugging Face (`IAHispano/HSPE`)](https://huggingface.co/IAHispano/HSPE)
- [Model Card & Limitations](https://github.com/IAHispano/HSPE/blob/main/paper/MODEL_CARD.md)
- [Controlled 6-Run Selection Decision](https://github.com/IAHispano/HSPE/blob/main/paper/release/DECISION.md)
- [12-Tracker pitch-benchmark v2.1 Report](https://github.com/IAHispano/HSPE/blob/main/paper/release/BENCHMARK_REPORT.md)
- [MIR-1K Independent Confirmation Report](https://github.com/IAHispano/HSPE/blob/main/paper/release/MIR1K_REPORT.md)

## License & Citation

- **Source code (`hspe/`, `scripts/`, `tests/`):** [MIT License](https://github.com/IAHispano/HSPE/blob/main/LICENSE).
- **Pretrained weights (`hspe_offline.{onnx,pt}`, `hspe_fast.{onnx,pt}`):** Released for research and non-commercial evaluation on [Hugging Face](https://huggingface.co/IAHispano/HSPE); see [paper/MODEL_CARD.md](https://github.com/IAHispano/HSPE/blob/main/paper/MODEL_CARD.md) for dataset provenance and licensing notes.

```bibtex
@misc{aznar2026hspe,
  author       = {Pascal Aznar},
  title        = {{HSPE}: Fast, Noise-Robust Harmonic--Spectral Pitch Estimation},
  howpublished = {\url{https://github.com/IAHispano/HSPE}},
  year         = {2026}
}
```
