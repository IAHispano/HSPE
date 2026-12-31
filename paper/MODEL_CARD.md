# HSPE Model Card

## v2.1.0 long-recording update

The [v2.1.0 files](https://huggingface.co/IAHispano/HSPE/tree/main/v2.1.0) use the same research and non-commercial evaluation terms. Install `hspe>=2.1.0` for the new model aliases and streaming state policy. Earlier clients use their existing version directories.

- **Offline** retains the v2.0.0 network parameters. A standard ONNX loop bounds the context to 2.5 seconds of output plus up to 600 ms on either side. The PyTorch checkpoint includes an export flag for this policy. Direct network calls still operate on one window.
- **Fast** uses a fine-tuned recurrent network with preactivations clipped to ±4. Its 40 ms lookahead excludes device buffers, resampling and computation. Call `flush()` at each recording boundary.
- The [evaluation notes](https://github.com/IAHispano/HSPE/blob/main/paper/v2.1.0/README.md) separate short-clip accuracy, long-input behavior and streaming agreement. Older tables and speed measurements below describe the corresponding earlier models.

In the local 90-cell pitch-benchmark run, **Offline scored 0.8304** and **Fast scored 0.8156**. Offline matched the v2.0.1 hotfix. Fast fell by 0.18 percentage points, with a paired 95% interval spanning zero. In a separate minute-long test, Fast improved from 0.9252 to 0.9375 on quiet audio following a loud section.

## Previous release · v2.0.0

Pretrained v2.0.0 weights live in the [versioned `v2.0.0/` directory](https://huggingface.co/IAHispano/HSPE/tree/main/v2.0.0) under the same research and non-commercial evaluation terms as V1 (`v1.1.0/` and root `v1.0.0` weights remain untouched for backwards compatibility). See [paper/v2.0.0/README.md](https://github.com/IAHispano/HSPE/blob/main/paper/v2.0.0/README.md) and the [Technical Paper](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf) for full ablations, negative experiments, per-corpus tables, and SHA-256 digests.

| Artifact (`v2.0.0/`) | Model | Mode | Params | ONNX Size | Pitch F1 (v2.1) | Clean F1 | MIR-1K F1 | Chirp Lag | 1-Core CPU Speed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v2.0.0/hspe_offline.onnx` | **HSPE (V2)** | Offline (`v2_clean_flagship`, zero FiLM/Resize) | 1,115,227 | 6.58 MB | **0.8295** (`11–0–0`) | **0.9506** | **0.9234** | **0.96 ms** (3/3 bands) | **62.0 ± 0.7× RT** |
| `v2.0.0/hspe_fast.onnx` | **HSPE-Fast (V2)** | Stateful causal (`40 ms` lookahead, 9/9 fused) | 122,395 | **0.96 MB** | **0.8177** (`10–1–0`, `+0.61 pp` vs V1.1) | **0.9502** | **0.8929** | **9.02 ms** (2/3 bands) | **277.2 ± 0.5× RT** |

- **Ablated simplification & gain invariance:** Deleted temporal FiLM, bilinear `Resize` (replaced with learned $4\times$ 1D PixelShuffle), raw dBFS inputs, and all six hand-crafted spectral voicing heuristics; lowered `SILENCE_PEAK` from `1e-3` to `1e-5`. Across a `-40 dB` input sweep on continuous harmonic audio above the `1e-7` floor, ONNX outputs drift by `< 0.011 c / < 0.0001` conf offline and `< 0.015 c / < 0.0009` conf fast (down from `0.50–0.82` confidence collapse in V1.1), closing the `OSFGlottis` quiet-clip gap (`0.9516` identity vs `0.9516` level).
- **Sub-millisecond all-band chirp alignment (`0.96 ms`):** Clean-audio time-reversal KL regularization ($\lambda_{\mathrm{sym}} = 0.50$, trained from scratch) cuts offline chirp lag to `0.60 ms` (`33–109 Hz` bass), `0.96 ms` (`109–361 Hz` mid), and `0.51 ms` (`361–1200 Hz` high) at zero inference cost while holding `room = 0.8671` and `scene+room+mic = 0.6984`.
- **Stateful causal streaming (`HSPE-Fast`):** Extends causal peak-RMS memory to `1.28 s` (`stream_left_frames = 151` in ONNX metadata), achieving `0 / 39,312` streaming-versus-batch voicing disagreements (`max_confidence_gap = 1.43×10⁻⁶`, `5.46 ms` p95 per 10 ms live chunk on 1 CPU core).
- **High-$F_0$-gated subharmonic roughness & honest caveats:** Simulated high-note $f_0/3$ drops stay below `1%` (`0.82%` offline, `0.59%` fast) and natural `VocalSet vocal_fry` improves `+0.41 pp` on Fast (`0.9666` vs `0.9625`), though offline `vocal_fry` (`0.9655`) and `lip_trill` (`0.9565`) remain slightly below V1.1 (`0.9709 / 0.9642`) and low-register `-18 dB` period-2 drops rise relative to ungated V1.1 (`17.11% / 16.99%` vs `0.21% / 2.66%`).

---

## Previous release · v1.1.0

Pretrained v1.1.0 weights live in the [versioned `v1.1.0/` directory](https://huggingface.co/IAHispano/HSPE/tree/main/v1.1.0) under the same research and non-commercial evaluation restrictions as v1.0.0 (root v1.0.0 weights remain untouched for backwards compatibility). See [paper/v1.1.0/README.md](https://github.com/IAHispano/HSPE/blob/main/paper/v1.1.0/README.md) and Appendix A of [hspe_paper.pdf](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf) for full metrics, natural-vocal caveats, and checksums.

| Artifact (`v1.1.0/`) | Model | Mode | Params | ONNX Size | Pitch F1 (v2.1) | MIR-1K F1 | Chirp Lag | 1-Core CPU Speed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `v1.1.0/hspe_offline.onnx` | **HSPE** | Offline noncausal (`tcn_bigru`) | 585,955 | 4.49 MB | **0.8247** (`−0.11 pp` vs v1.0) | **0.9144** | **2.00 ms** | **65.4× RT** |
| `v1.1.0/hspe_fast.onnx` | **HSPE-Fast** | Stateful causal (`40 ms` lookahead, 9/9 fused) | 122,787 | **0.97 MB** | **0.8116** (`+0.16 pp` vs v1.0) | **0.8775** | **9.31 ms** | **268.0× RT** (`264.9×` stateful retest) |

- **Subharmonic roughness robustness:** Phase-locked period-2/3 modulation fine-tuning cuts simulated high-F0 `f0/3` errors from `72.09% → 0.00%` (`HSPE`) and `48.01% → 1.41%` (`HSPE-Fast`), with a reported trade-off on held-out natural VocalSet `vocal_fry` (`0.9794 → 0.9709` / `0.9760 → 0.9625`).
- **Stateful causal streaming (`HSPE-Fast`):** Exposes an overridable `history` initializer (`[1, committed, 64]`, empty default for batch calls) and a `states` output (`[1, frames, 64]`), eliminating live voicing mismatches (`22 → 0` across 3,907 10 ms frames at `2.63 ms` median / `2.68 ms` p95 per chunk; `0 / 39,312` across 50 MIR-1K vocals with irregular chunks, max confidence gap `1.25×10⁻⁶`). Direct ONNX Runtime batch consumers should request `["pitch", "confidence"]` by name.

---

## Original release · v1.0.0

**HSPE (Harmonic-Spectral Pitch Estimation)** is a standalone, self-contained 100 Hz (`hop = 160` @ `16 kHz` = `10 ms`) neural fundamental frequency ($F_0$) and voicing-confidence estimator covering six full octaves (`32.7–2134 Hz`, C1–C7+).

---

## 1. Released Artifacts

| Artifact | Model | Mode | Params | ONNX Size | Max PyTorch–ONNX Diff | 1-Core CPU Speed (Ryzen 5 5600) |
|---|---|---|---:|---:|---:|---:|
| `hspe_offline.onnx` | **HSPE** | Offline noncausal (`tcn_bigru`) | 585,955 | 4.49 MB | 0.0018 cents / 0.0 conf | **65.7 ± 0.5× RT** |
| `hspe_fast.onnx` | **HSPE-Fast** | Strictly causal (`40 ms` lookahead, 9/9 `Pad→Conv` fused) | 122,787 | **0.97 MB** | 0.0022 cents / 0.0 conf | **270.6 ± 2.2× RT** |

All release artifacts and cryptographic digests are listed in `SHA256SUMS` and `MANIFEST.json`.

---

## 2. Benchmark Performance (`pitch-benchmark` v2.1)

Evaluated locally on all 10 `pitch-benchmark` v2.1 corpora (`APLAWD`, `AVID`, `Bach10Synth`, `FDA`, `KEELE`, `OSFGlottis`, `SVD`, `SpeechSynth`, `URMP`, `Vocadito`) across the full `2³` degraded acoustic matrix (`scene`, `room`, `mic` and all interactions; 90 matched cells per tracker, 0 failures, 20,000 paired clip bootstrap draws, single-core pinned idle CPU speed on AMD Ryzen 5 5600):

| Tracker | Pitch F1@50c ↑ [95% CI] | Voicing F1 ↑ | Clean F1 ↑ | `room` ↑ | `scene+room+mic` ↑ | `<10c` ↑ | `<25c` ↑ | `<50c` ↑ | Oct↑ / Oct↓ ↓ | Chirp Lag (ms) ↓ | 1-Core CPU ×RT ↑ | Dominance (W–L–U) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **HSPE** | **0.826** [0.812, 0.838] | **0.868** | 0.945 | **0.869** | **0.698** | **75.5%** | **88.8%** | **93.8%** | **0.20 / 0.11%** | 2.43 | 65.7 ± 0.5 | **11–0–0** |
| **HSPE-Fast** | **0.810** [0.797, 0.822] | **0.857** | 0.947 | **0.857** | **0.666** | 71.5% | 87.2% | 92.8% | 0.25 / 0.23% | 10.23 | **270.6 ± 2.2** | **10–1–0** |
| AstraF0 | 0.785 [0.768, 0.801] | 0.841 | 0.944 | 0.791 | 0.629 | 69.8% | 85.1% | 91.7% | 0.26 / 0.16% | 0.72 | 320.0 ± 1.9 | 7–2–2 |
| SwiftF0 | 0.781 [0.768, 0.795] | 0.844 | **0.949** | 0.784 | 0.628 | 67.7% | 84.8% | 91.4% | 0.34 / 0.42% | 0.92 | 151.7 ± 0.4 | 7–2–2 |
| RMVPE | 0.768 [0.752, 0.783] | 0.837 | 0.943 | 0.786 | 0.591 | 68.5% | 83.3% | 89.8% | 0.76 / 0.52% | 0.30 | 11.8 ± 0.2 | 7–2–2 |
| FCPE | 0.728 [0.712, 0.742] | 0.812 | 0.935 | 0.744 | 0.513 | 66.0% | 82.1% | 89.3% | 0.73 / 1.02% | 1.34 | 33.0 ± 0.3 | 6–5–0 |
| PESTO | 0.680 [0.663, 0.697] | 0.850 | 0.868 | 0.674 | 0.485 | 38.3% | 71.3% | 81.5% | 3.39 / 0.80% | 2.34 | 14.4 ± 0.0 | 5–6–0 |
| SHS | 0.657 [0.640, 0.672] | 0.773 | 0.894 | 0.675 | 0.454 | 58.7% | 79.0% | 85.9% | 1.43 / 1.65% | 0.41 | **860.8 ± 26.6** | 3–7–1 |
| Praat | 0.651 [0.634, 0.667] | 0.815 | 0.925 | 0.706 | 0.416 | 57.1% | 70.7% | 78.0% | 0.40 / 4.47% | **0.01** | 452.0 ± 1.8 | 3–7–1 |
| Harvest | 0.600 [0.584, 0.614] | 0.782 | 0.826 | 0.611 | 0.404 | 56.2% | 71.8% | 81.0% | 0.64 / 0.68% | 0.21 | 9.4 ± 0.1 | 2–9–0 |
| DIO | 0.560 [0.541, 0.577] | 0.710 | 0.880 | 0.637 | 0.288 | 53.5% | 70.2% | 79.5% | 1.67 / 1.07% | 0.05 | 121.0 ± 4.9 | 1–10–0 |
| pYIN | 0.506 [0.482, 0.525] | 0.656 | 0.678 | 0.605 | 0.336 | 52.2% | 71.5% | 82.4% | 0.53 / 1.77% | 0.80 | 42.3 ± 1.1 | 0–11–0 |

### Highlighted Gains
- **#1 & #2 Overall Dominance:** **HSPE** achieves unanimous **`11–0–0`** dominance (`+4.12 pp` over AstraF0, `+4.48 pp` over SwiftF0, `+5.77 pp` over RMVPE); strictly causal **HSPE-Fast** (`0.97 MB`, `40 ms` lookahead) achieves **`10–1–0`** dominance (`+2.54 pp` over AstraF0, `+2.90 pp` over SwiftF0, `+4.20 pp` over RMVPE) while running at **`270.6× RT`** (`1.78×` faster than SwiftF0).
- **Reverberation & Compound Degradations:** Under `room` / `room+mic`, **HSPE** reaches **`0.869 / 0.870`** and **HSPE-Fast** reaches **`0.857 / 0.856`** vs AstraF0 `0.791 / 0.796`, RMVPE `0.786 / 0.785`, and SwiftF0 `0.784 / 0.783`. Under `scene+room+mic`, **HSPE** reaches **`0.698`** and **HSPE-Fast** reaches **`0.666`** vs AstraF0 `0.629`, SwiftF0 `0.628`, and RMVPE `0.591`.
- **Calibrated Default Threshold ($\theta = 0.50$):** Without benchmark threshold tuning, **HSPE** achieves **`0.8218`** (`-0.40 pp` vs $\theta^*=0.40$) and **HSPE-Fast** achieves **`0.8099`** (`-0.01 pp` vs $\theta^*=0.45$).

---

## 3. Architecture Selection & Training Provenance

### Controlled 6-Run Paired Architecture Study (`PROTOCOL.md`, `DECISION.md`)
Before training the final 65-epoch offline weights, we ran a pre-registered 3-seed paired comparison (`seeds = 42, 137, 2026`; alternating run order; fixed singer-disjoint splits; fixed 35 epochs × 12,000 examples; batch 16; 7-epoch SWA; 585,955 parameters each):

- **Direct BiGRU (`D`, `tcn_bigru`):** Mean Pitch F1 **`0.82113`** (SD `0.00436`, range `0.81812–0.82613`), Default@0.5 `0.82019`, Voicing F1 `0.86367`, interleaved 1-core speed **`65.92× RT`**.
- **Symmetric BiGRU (`S`, `tcn_bigru_sym`):** Mean Pitch F1 `0.81564` (SD `0.00188`, range `0.81355–0.81718`), Default@0.5 `0.81370`, Voicing F1 `0.85987`, interleaved 1-core speed `63.17× RT`, tighter median worst chirp lag (`0.85 ms` vs `5.51 ms`).
- **Paired difference (`D − S`):** **`+0.549 pp`** (paired clip bootstrap 95% CI **`[+0.325, +0.819] pp`**, 20,000 draws). `D` beat `S` on all 3 seeds and across all 10 leave-one-corpus-out subsets (`[+0.378, +0.631] pp`), gaining `~+1.0 pp` on every reverberant cell because real room impulse responses decay causally forward in time.
- **Final 65-epoch offline fit (`HSPE`):** Trained `tcn_bigru` (seed 137) on the identical singer-disjoint split for 65 epochs (13-epoch SWA). Internal validation rose from `0.9255` to **`0.9331`** (`Voicing F1 0.9519`), benchmark Pitch F1 rose to **`0.8258`**, and worst chirp lag halved (`5.51 → 2.43 ms`).
- **Final 50-epoch causal fit (`HSPE-Fast`):** Upgraded `tcn_realtime` (`0.7261`, `100.9× RT`) to `tcn_fast` (`0.8100`, `270.6× RT`, `0.97 MB` ONNX) via `9/9` ONNX `Pad→Conv` fusion (`+48.6%` bit-exact speedup), single `60 ms` STFT, `B = 24`, `C = 16`, causal `1×64` GRU (`0 ms` lookahead, `40 ms` total bounded lookahead), `35%` cold-start training (`APLAWD 0.418 → 0.775`, `SVD 0.588 → 0.781`), and cross-$B$ clean-teacher distillation from frozen offline `HSPE`.

### Training Data & Split Audit (`split_audit.json`)
- **8 training corpora (~60 h total, strictly disjoint from all 10 `pitch-benchmark` eval corpora and MIR-1K):**
  - Speech + EGG (official `pitch-benchmark` train split): `PTDB-TUG` (4,530 train), `MOCHA-TIMIT` (3,540), `CMU Arctic` (3,241)
  - Real solo singing: `VocalSet` (16 train / 2 calibration / 2 validation singers), `GTSinger` (16 train / 2 calibration / 2 validation singers)
  - Exact-F0 synthetic singing: `SynthSing` (2,851 train; 63 cross-partition derivatives excluded by exact donor audit)
  - Instruments & stems (official `pitch-benchmark` train split): `MDBStemSynth` (214), `NSynth` (8,483)
- **Augmentation pools:** Official `pitch-benchmark` train pools (`LibriSpeech`, `TAU2019`, `MUSDB18`, `simulated_rirs`) plus colored noise, missing-fundamental HPFs to `420 Hz`, soft saturation, and MP3 — strictly disjoint from all eval pools (`DEMAND`, `AISHELL-3`, `MIR-1K`, `OpenAIR`, `real_rirs_isotropic_noises`).
- **Totals:** 28,095 train / 1,051 calibration / 1,068 validation clips (30,214 unique PCM recordings).
- **Contamination check:** Decoded FLAC STREAMINFO MD5 comparison found zero exact full-recording matches against all 3,395 `pitch-benchmark` evaluation waveforms.

---

## 4. Independent Singing Confirmation (MIR-1K)

Evaluated across all **1,000 MIR-1K singing clips (19 unseen singers)** under isolated clean vocals and `+10, +5, 0 dB` karaoke accompaniment mixtures at frozen default thresholds ($\theta = 0.50$ for HSPE and HSPE-Fast; 5,000 paired clip bootstrap draws; full report in `MIR1K_REPORT.md`):

| Tracker | Exposure | Clean ↑ | +10 dB ↑ | +5 dB ↑ | 0 dB ↑ | Macro F1@50c ↑ [95% CI] | Voicing F1 ↑ | RPA@50c ↑ | RPA@10c ↑ | Oct % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HSPE** | Zero-shot (60 h) | 0.9517 | **0.9328** | **0.9102** | **0.8614** | **0.9140** [0.9109, 0.9170] | **0.9440** | **0.9383** | **0.5590** | **0.23%** |
| **HSPE-Fast** | Zero-shot (60 h) | 0.9344 | 0.9074 | 0.8713 | 0.7915 | 0.8761 [0.8715, 0.8804] | 0.9167 | 0.9162 | 0.5170 | 0.38% |
| SwiftF0 | Zero-shot | 0.9366 | 0.8736 | 0.8184 | 0.7116 | 0.8350 [0.8303, 0.8397] | 0.9005 | 0.8820 | 0.4853 | 1.11% |
| FCPE | Zero-shot | **0.9780** | 0.8818 | 0.7899 | 0.6029 | 0.8132 [0.8081, 0.8181] | 0.8640 | 0.8756 | 0.5187 | 1.76% |
| Harvest | Zero-shot (DSP) | 0.8167 | 0.6952 | 0.5438 | 0.3232 | 0.5947 [0.5879, 0.6018] | 0.8243 | 0.6602 | 0.3659 | 3.04% |
| Praat | Zero-shot (DSP) | 0.9575 | 0.5683 | 0.3456 | 0.1858 | 0.5143 [0.5068, 0.5216] | 0.8703 | 0.5471 | 0.3437 | 13.76% |
| RMVPE$^\dagger$ | In-domain (MIR-1K) | 0.9646 | 0.9669 | 0.9546 | 0.9158 | 0.9505 [0.9486, 0.9523] | 0.9616 | 0.9684 | 0.6081 | 0.11% |
| AstraF0$^\ddagger$ | 5kh + RMVPE ens. | 0.9754 | 0.9682 | 0.9514 | 0.8997 | 0.9487 [0.9466, 0.9507] | 0.9602 | 0.9677 | 0.6272 | 0.13% |
| PESTO$^\dagger$ | In-domain (MIR-1K) | 0.9579 | 0.8428 | 0.7765 | 0.6613 | 0.8096 [0.8057, 0.8136] | 0.8826 | 0.9076 | 0.3967 | 1.98% |

Zero-shot **HSPE** beats SwiftF0 by **`+7.90 pp`** macro (**`+14.98 pp`** at `0 dB`), FCPE by **`+10.08 pp`** (**`+25.85 pp`** at `0 dB`), and MIR-1K-trained PESTO (`mir-1k_g7`) by **`+10.44 pp`** (**`+20.01 pp`** at `0 dB`); strictly causal **HSPE-Fast** also beats SwiftF0 by **`+4.11 pp`** (`+8.00 pp` at `0 dB`) and FCPE by **`+6.29 pp`**. At $\theta=0.40$, HSPE scores `0.9125` (and 35-epoch `D137` scores `0.9064`).

---

## 5. Known Limitations & Honest Caveats

1. **Timing alignment & chirp overshoot:** Offline **HSPE** trades `+2.43 ms` clean chirp lag (`<1/4` hop; vs PESTO `2.34 ms`, HarmoF0 `4.11 ms`, PENN `11.46 ms`) for `+1.0 pp` causal room-reverb gain (`tcn_bigru_sym` offers `0.85 ms`). Causal **HSPE-Fast** shows `+10.23 ms` overshoot on slow anechoic chirps (unchecked `<109 Hz` as in AstraF0/SwiftF0/RMVPE) due to causal forward extrapolation learned under room reverb and minimum-phase filters; on real human singing (MIR-1K), its alignment offset relative to Praat is `+3.87 ms` (only `+1.06 ms` past offline HSPE and `+1.76 ms` past SwiftF0, with `15.86c` min RMSE vs SwiftF0 `16.43c`), and we deliberately avoid synthetic chirp-probe fine-tuning.
2. **Degradation-taxonomy alignment & dense karaoke mixtures:** Because HSPE trains on the official `pitch-benchmark` train pools and mirrors its 4-stage `scene`/`room`/`mic`/`level` factorial degradation pipeline (apples-to-apples with SwiftF0), its `pitch-benchmark` margins over trackers trained outside that pipeline (`RMVPE`, `FCPE`, `PESTO`, `AstraF0`) partially reflect matched degradation coverage. On independent MIR-1K dense karaoke accompaniment mixtures, in-domain RMVPE (`0.9505`) and 5,000 h / RMVPE-ensemble-distilled AstraF0 (`0.9487`) retain a `~3.5 pp` edge over 60 h zero-shot HSPE (`0.9140`). Scaling singing-with-music training beyond 60 h is the clearest path to close this gap.
3. **Speech speaker metadata:** Real singing splits (`VocalSet`, `GTSinger`) and derived synthetic clips (`SynthSing`) are strictly singer- and donor-disjoint; prepared speech corpora (`PTDB`, `MOCHA`, `CMUArctic`) remain split by unique recording because prepared inputs lacked verified speaker IDs.
4. **Monophonic scope & sub-60 Hz odd-harmonic attenuation:** HSPE estimates a single dominant pitch contour (`32.7–2134 Hz`) and shows octave-up risk below `60 Hz` when all odd harmonics are attenuated by ≥ 20 dB.

---

## 6. License & Citation

- **Source code (`hspe/`, `scripts/`, `tests/`):** MIT License.
- **Pretrained weights (`hspe_offline.{onnx,pt}`, `hspe_fast.{onnx,pt}`):** Released for research and non-commercial evaluation; training aggregates heterogeneous public corpora (including GTSinger, which carries non-commercial / share-alike terms). Commercial deployment requires independent dataset-license review or retraining on commercially cleared corpora.

```bibtex
@misc{aznar2026hspe,
  author       = {Pascal Aznar},
  title        = {{HSPE}: Fast, Noise-Robust Harmonic--Spectral Pitch Estimation},
  howpublished = {\url{https://github.com/IAHispano/HSPE}},
  year         = {2026}
}
```
