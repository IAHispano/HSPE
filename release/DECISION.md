# HSPE Offline Final Architecture & Candidate Decision

**Winning architecture:** `D` — `tcn_bigru` (Direct BiGRU (separate fwd/bwd))

**Selected final checkpoint:** `D137` ([model.onnx](runs/finals/D137/model.onnx), [weights.pt](runs/finals/D137/weights.pt), `sha256:a71125c42c602303…`)

**Rule path:** `primary_macro_pitch_f1` — |mean(S) - mean(D)| = 0.549 pp >= 0.250 pp; D (tcn_bigru) leads on mean macro pitch F1.

**Checkpoint selection rule (within `D`):** chosen by maximum internal validation pitch F1 (`0.92547`), then internal validation voicing F1 (`0.94638`), then smallest seed (`137`). Benchmark scores were NOT used to pick the seed (highest benchmark seed in `D` was `D2026` at `0.82613`).

> **Scope & interpretation:** This decision follows the fixed rule in [PROTOCOL.md](runs/finals/PROTOCOL.md) on the development pitch-benchmark corpora. The 0.25 pp practical tie margin is an engineering preference, not a statistical equivalence test. Clip bootstrap intervals reflect clip resampling conditional on the observed seeds and corpora. An independent confirmation test set is still required before claiming universal generalization.

## 1. Architecture Summary (3 Paired Seeds: 42, 137, 2026)

| Architecture | Preset | Mean Pitch F1 ↑ | Seed SD | Mean Default@0.5 F1 ↑ | Mean Voicing F1 ↑ | Mean Clean F1 ↑ | Median Worst Chirp Lag (ms) ↓ | Min Chirp Bands | Median 1-Core Speed (×RT) ↑ | Mean Int. Val F1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D** | `tcn_bigru` | **0.82113** | 0.00436 | 0.82019 | 0.86367 | 0.94377 | 5.513 | 2/3 | 65.92 | 0.92504 |
| **S** | `tcn_bigru_sym` | **0.81564** | 0.00188 | 0.81370 | 0.85987 | 0.94304 | 0.848 | 2/3 | 63.17 | 0.92488 |

- **Architecture mean difference (`S - D`):** `-0.549 pp` (paired clip bootstrap 95% CI: `[-0.819, -0.325] pp`, `20,000` draws).
- **Practical tie (< 0.250 pp):** `NO`.
- **All 6 runs have >= 2 measured chirp bands:** `YES`.
- **One-core speed source:** `interleaved_single_core` (per-run `speed_HSPE.json` medians: D=62.27×, S=63.04×; direction agrees=False).

## 2. Individual Runs (All Six Controlled Fits)

| Run | Preset | Seed | Bench Pitch F1 ↑ [95% CI] | θ | Default@0.5 F1 ↑ | Voicing F1 ↑ | Clean F1 ↑ | Int. Val Pitch F1 ↑ | Int. Val Voicing F1 ↑ | Worst Lag (ms) ↓ (Bands) | 1-Core ×RT ↑ | Train (min) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D42 | `tcn_bigru` | 42 | 0.81914 [0.8055, 0.8324] | 0.425 | 0.81806 | 0.86316 | 0.94361 | 0.92449 | 0.94605 | 3.217 (2/3) | 65.80 | 72.5 |
| S42 | `tcn_bigru_sym` | 42 | 0.81355 [0.7989, 0.8267] | 0.425 | 0.81093 | 0.85653 | 0.94242 | 0.92459 | 0.94530 | 0.434 (2/3) | 63.17 | 70.1 |
| S137 | `tcn_bigru_sym` | 137 | 0.81718 [0.8034, 0.8300] | 0.400 | 0.81431 | 0.85958 | 0.94288 | 0.92519 | 0.94549 | 2.045 (3/3) | 63.24 | 70.2 |
| D137 **(selected)** | `tcn_bigru` | 137 | 0.81812 [0.8051, 0.8310] | 0.425 | 0.81654 | 0.86200 | 0.94264 | 0.92547 | 0.94638 | 5.513 (3/3) | 65.97 | 69.8 |
| D2026 | `tcn_bigru` | 2026 | 0.82613 [0.8133, 0.8383] | 0.450 | 0.82597 | 0.86584 | 0.94507 | 0.92516 | 0.94717 | 8.269 (3/3) | 65.92 | 69.8 |
| S2026 | `tcn_bigru_sym` | 2026 | 0.81619 [0.8027, 0.8293] | 0.425 | 0.81586 | 0.86351 | 0.94382 | 0.92486 | 0.94762 | 0.848 (2/3) | 63.09 | 70.1 |

## 3. Paired Seed Differences (`S - D`)

| Seed | D Pitch F1 | S Pitch F1 | Δ Pitch F1 (S − D) | Paired Clip 95% CI | Δ Default@0.5 | Δ Voicing F1 | D Lag (ms) | S Lag (ms) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 42 | 0.81914 | 0.81355 | -0.559 pp | [-1.013, -0.215] pp | -0.713 pp | -0.664 pp | 3.217 | 0.434 |
| 137 | 0.81812 | 0.81718 | -0.094 pp | [-0.568, +0.285] pp | -0.223 pp | -0.242 pp | 5.513 | 2.045 |
| 2026 | 0.82613 | 0.81619 | -0.995 pp | [-1.294, -0.629] pp | -1.011 pp | -0.233 pp | 8.269 | 0.848 |

## 4. Chirp Timing Alignment & Missing Bands

| Model | Low Band (32.7–108.7 Hz) | Mid Band (108.7–361.1 Hz) | High Band (361.1–1200 Hz) | Measured Bands | Worst Abs Offset (ms) ↓ |
|---|---:|---:|---:|---:|---:|
| D42 | **MISSING** | +3.217 ms | +2.365 ms | 2/3 | 3.217 |
| S42 | **MISSING** | +0.254 ms | +0.434 ms | 2/3 | 0.434 |
| S137 | +2.045 ms | +0.432 ms | +0.521 ms | 3/3 | 2.045 |
| D137 | +5.513 ms | +2.626 ms | +2.399 ms | 3/3 | 5.513 |
| D2026 | +8.269 ms | +4.008 ms | +2.170 ms | 3/3 | 8.269 |
| S2026 | **MISSING** | +0.848 ms | +0.028 ms | 2/3 | 0.848 |
| BiGRU-35 | **MISSING** | +3.432 ms | +2.364 ms | 2/3 | 3.432 |
| V1-83 | +0.667 ms | +0.113 ms | +0.428 ms | 3/3 | 0.667 |
| V1-160 | **MISSING** | +0.168 ms | +0.507 ms | 2/3 | 0.507 |
| V2-83 | **MISSING** | +0.268 ms | +0.442 ms | 2/3 | 0.442 |
| TCN-35 | **MISSING** | +0.321 ms | +0.391 ms | 2/3 | 0.391 |
| SwiftF0 | **MISSING** | +0.925 ms | +0.403 ms | 2/3 | 0.925 |
| RMVPE | **MISSING** | +0.254 ms | -0.295 ms | 2/3 | 0.295 |

## 5. Corpus Sensitivity & Leave-One-Corpus-Out (LOCO)

| Corpus | D Mean Pitch F1 | S Mean Pitch F1 | Δ (S − D) | LOCO Mean Δ (S − D) | Crosses 0.25 pp Band? |
|---|---:|---:|---:|---:|---|
| APLAWD | 0.78380 | 0.77845 | -0.536 pp | -0.551 pp | no |
| AVID | 0.75567 | 0.74632 | -0.935 pp | -0.506 pp | no |
| Bach10Synth | 0.92855 | 0.93046 | +0.191 pp | -0.631 pp | no |
| FDA | 0.75745 | 0.74965 | -0.780 pp | -0.524 pp | no |
| KEELE | 0.79258 | 0.79434 | +0.176 pp | -0.630 pp | no |
| OSFGlottis | 0.75043 | 0.74993 | -0.050 pp | -0.605 pp | no |
| SVD | 0.79016 | 0.76923 | -2.092 pp | -0.378 pp | no |
| SpeechSynth | 0.87038 | 0.86341 | -0.697 pp | -0.533 pp | no |
| URMP | 0.88385 | 0.88305 | -0.080 pp | -0.601 pp | no |
| Vocadito | 0.89843 | 0.89154 | -0.690 pp | -0.534 pp | no |

## 6. Recording Conditions & Pitch Accuracy Ladder

| Model | clean | level | scene | room | mic | scene+room | scene+mic | room+mic | scene+room+mic | <10c | <25c | <50c | Oct↑ | Oct↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D137 | 0.9426 | 0.9476 | 0.7700 | 0.8661 | 0.9491 | 0.6935 | 0.7699 | 0.8652 | 0.6835 | 75.2 | 88.6 | 93.8 | 0.20 | 0.11 |
| BiGRU-35 | 0.9436 | 0.9469 | 0.7821 | 0.8692 | 0.9485 | 0.7067 | 0.7799 | 0.8681 | 0.6999 | 75.8 | 89.2 | 94.2 | 0.20 | 0.10 |
| V1-83 | 0.9416 | 0.9445 | 0.7746 | 0.8645 | 0.9453 | 0.7032 | 0.7720 | 0.8642 | 0.6907 | 75.6 | 88.8 | 93.8 | 0.18 | 0.11 |
| V1-160 | 0.9415 | 0.9447 | 0.7810 | 0.8638 | 0.9451 | 0.6921 | 0.7794 | 0.8637 | 0.6826 | 75.1 | 88.2 | 93.3 | 0.20 | 0.14 |
| V2-83 | 0.9427 | 0.9462 | 0.7771 | 0.8587 | 0.9465 | 0.6950 | 0.7720 | 0.8589 | 0.6850 | 75.5 | 88.6 | 93.5 | 0.24 | 0.17 |
| TCN-35 | 0.9453 | 0.9479 | 0.7663 | 0.8484 | 0.9478 | 0.6722 | 0.7632 | 0.8466 | 0.6611 | 74.8 | 88.5 | 93.5 | 0.23 | 0.12 |
| SwiftF0 | 0.9486 | 0.9563 | 0.7536 | 0.7840 | 0.9557 | 0.6363 | 0.7515 | 0.7831 | 0.6275 | 67.7 | 84.8 | 91.4 | 0.34 | 0.42 |
| RMVPE | 0.9430 | 0.9446 | 0.7488 | 0.7864 | 0.9441 | 0.6042 | 0.7401 | 0.7849 | 0.5913 | 68.5 | 83.3 | 89.8 | 0.76 | 0.52 |

## 7. Historical Comparators & Regression Audit

> Historical HSPE checkpoints (`BiGRU-35`, `V1-83`, `V1-160`, `V2-83`, `TCN-35`) were trained on an earlier split that overlapped with newly held-out singers; they are **never** ranked on the new internal partitions and appear here purely as benchmark comparators.

| Comparator | Pitch F1 ↑ | Δ (`D137` − Comp) | Paired Clip 95% CI | Voicing F1 ↑ | Default@0.5 F1 ↑ | Clean F1 ↑ | Worst Lag (ms) ↓ | 1-Core ×RT ↑ |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| BiGRU-35 | 0.82515 | -0.703 pp | [-1.102, -0.216] pp | 0.86295 | 0.82420 | 0.94359 | 3.432 (2/3) | 65.91 |
| V1-83 | 0.81988 | -0.176 pp | [-0.795, +0.589] pp | 0.86069 | 0.81101 | 0.94164 | 0.667 (3/3) | 63.06 |
| V1-160 | 0.81904 | -0.091 pp | [-0.585, +0.568] pp | 0.87073 | 0.80271 | 0.94148 | 0.507 (2/3) | 63.14 |
| V2-83 | 0.81741 | +0.071 pp | [-0.465, +0.726] pp | 0.86458 | 0.80376 | 0.94268 | 0.442 (2/3) | 63.23 |
| TCN-35 | 0.80668 | +1.144 pp | [+0.525, +1.951] pp | 0.84582 | 0.80442 | 0.94533 | 0.391 (2/3) | 70.44 |
| SwiftF0 | 0.78100 | +3.712 pp | [+2.899, +4.454] pp | 0.84409 | 0.78100 | 0.94861 | 0.925 (2/3) | 151.73 |
| RMVPE | 0.76805 | +5.007 pp | [+3.940, +6.228] pp | 0.83707 | 0.76636 | 0.94302 | 0.295 (2/3) | 11.83 |

### Flagged Regressions vs Historical HSPE Checkpoints

- Pitch F1 vs BiGRU-35: D137 = 0.81812 vs BiGRU-35 = 0.82515 (-0.703 pp)
- Voicing F1 vs BiGRU-35: D137 = 0.86200 vs BiGRU-35 = 0.86295 (-0.095 pp)
- Clean Pitch F1 vs BiGRU-35: D137 = 0.94264 vs BiGRU-35 = 0.94359 (-0.094 pp)
- Worst chirp offset vs BiGRU-35: D137 = 5.513 ms (3/3 bands) vs BiGRU-35 = 3.432 ms (2/3 bands)
- Pitch F1 vs V1-160: D137 = 0.81812 vs V1-160 = 0.81904 (-0.091 pp)
- Voicing F1 vs V1-160: D137 = 0.86200 vs V1-160 = 0.87073 (-0.874 pp)
- Worst chirp offset vs V1-160: D137 = 5.513 ms (3/3 bands) vs V1-160 = 0.507 ms (2/3 bands)
- Pitch F1 vs V1-83: D137 = 0.81812 vs V1-83 = 0.81988 (-0.176 pp)
- Worst chirp offset vs V1-83: D137 = 5.513 ms (3/3 bands) vs V1-83 = 0.667 ms (3/3 bands)
- Voicing F1 vs V2-83: D137 = 0.86200 vs V2-83 = 0.86458 (-0.258 pp)
- Clean Pitch F1 vs V2-83: D137 = 0.94264 vs V2-83 = 0.94268 (-0.004 pp)
- Worst chirp offset vs V2-83: D137 = 5.513 ms (3/3 bands) vs V2-83 = 0.442 ms (2/3 bands)

