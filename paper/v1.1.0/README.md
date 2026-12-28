# HSPE v1.1.0 evaluation & release notes

Local comparison against v1.0.0, 28 December 2026. All paired deltas run from v1.0.0 to v1.1.0. F1 uses a 0–1 scale; changes and 95% confidence intervals use percentage points.

## Summary of changes

1. **Subharmonic roughness robustness:** Both **HSPE** (`hspe_offline.onnx`, `4.49 MB`, `585,955` params) and **HSPE-Fast** (`hspe_fast.onnx`, `0.97 MB`, `122,787` params) were fine-tuned for 12 epochs with phase-locked period-2 (`f0/2`) and period-3 (`f0/3`) vocal-roughness amplitude modulation (`22%` probability on eligible voiced examples, equal period-2/3 split; Fast distilled from the updated v1.1.0 offline teacher with weight `0.35`).
2. **Stateful causal streaming parity (`HSPE-Fast`):** The exported `hspe_fast.onnx` graph now exposes an overridable `history` initializer (`[1, committed, 64]`, default empty for batch calls) and a third `states` output (`[1, frames, 64]`), preserving recurrent GRU state across chunk trims and long-audio window boundaries while keeping the exact `40 ms` causal lookahead and `9/9` fused `Pad→Conv` layers. `HSPEStream` also preserves `soxr.ResampleStream` filter state across non-16 kHz chunks until `flush()`.

## Pitch-benchmark v2.1

Each model completed all 90 matched cells (10 corpora × 8 degradations + clean) without failed clips. The headline score averages the 10 corpora across the 8 degraded conditions; clean audio is reported separately. The original v1.0.0 cells reproduce the released scores. Clips, split roles, and threshold grids match across versions, and the paired bootstrap recalibrates thresholds in each of 20,000 draws. State-carrying export for `HSPE-Fast` reproduces batch scores bit-identically ([state-only.json](state-only.json), `Δ = 0.0`). This local comparison does not establish a new leaderboard ranking.

| Model | Pitch F1 | Change [95% CI] | Threshold | F1 at 0.5 |
|:--|--:|--:|--:|--:|
| HSPE | 0.82578 → 0.82467 | −0.111 [−0.422, +0.181] | 0.400 → 0.400 | 0.82181 → 0.82190 |
| HSPE-Fast | 0.81000 → 0.81156 | +0.156 [−0.049, +0.344] | 0.450 → 0.475 | 0.80991 → 0.81164 |

| Model | Clean pitch F1 | Voicing F1 | `<10c` | `<50c` | Octave up | Octave down |
|:--|--:|--:|--:|--:|--:|--:|
| HSPE | 0.94460 → 0.94208 | 0.86807 → 0.86773 | 75.49% → 75.55% | 93.81% → 93.75% | 0.197% → 0.276% | 0.113% → 0.056% |
| HSPE-Fast | 0.94668 → 0.94735 | 0.85688 → 0.85590 | 71.48% → 71.56% | 92.82% → 93.10% | 0.251% → 0.357% | 0.226% → 0.106% |

Octave errors use the benchmark's trusted true-positive voiced frames. Individual corpus and panel differences are descriptive.

| Corpus | HSPE | HSPE-Fast |
|:--|--:|--:|
| APLAWD | 0.80022 → 0.80794 | 0.77454 → 0.77625 |
| AVID | 0.75217 → 0.74241 | 0.76172 → 0.76465 |
| Bach10Synth | 0.92356 → 0.92380 | 0.91536 → 0.91344 |
| FDA | 0.76839 → 0.77080 | 0.74585 → 0.74469 |
| KEELE | 0.79007 → 0.77045 | 0.80533 → 0.79879 |
| OSFGlottis | 0.76287 → 0.76533 | 0.73622 → 0.74270 |
| SVD | 0.79959 → 0.79985 | 0.78094 → 0.78201 |
| SpeechSynth | 0.87006 → 0.87282 | 0.84938 → 0.85072 |
| URMP | 0.89267 → 0.89366 | 0.86492 → 0.86910 |
| Vocadito | 0.89818 → 0.89964 | 0.86576 → 0.87326 |

| Degradation | HSPE | HSPE-Fast |
|:--|--:|--:|
| level | 0.94855 → 0.94608 | 0.95065 → 0.95163 |
| scene | 0.78474 → 0.78501 | 0.76432 → 0.76827 |
| room | 0.86903 → 0.86636 | 0.85650 → 0.85632 |
| mic | 0.94961 → 0.94862 | 0.95066 → 0.95157 |
| scene_room | 0.70351 → 0.70383 | 0.67590 → 0.67585 |
| scene_mic | 0.78296 → 0.78420 | 0.75995 → 0.76459 |
| room_mic | 0.86968 → 0.86708 | 0.85642 → 0.85741 |
| scene_room_mic | 0.69816 → 0.69619 | 0.66562 → 0.66684 |

## MIR-1K singing regression

All 1,000 clips (19 unseen singers) were evaluated at threshold `0.5`. Each condition pools frame counts for pitch F1 within 50 cents, and the mean weights all four conditions equally (5,000 paired clip bootstrap draws). Because a 50-clip stride subset informed the simulated stress test below, treat this as a regression check.

| Model | Mean pitch F1 | Change [95% CI] |
|:--|--:|--:|
| HSPE | 0.91405 → 0.91439 | +0.034 [−0.068, +0.139] |
| HSPE-Fast | 0.87614 → 0.87747 | +0.133 [+0.036, +0.228] |

| Vocal / accompaniment | HSPE | HSPE-Fast |
|:--|--:|--:|
| clean | 0.95174 → 0.95274 | 0.93436 → 0.93508 |
| +10 dB | 0.93284 → 0.93316 | 0.90738 → 0.90716 |
| +5 dB | 0.91024 → 0.91094 | 0.87131 → 0.87151 |
| 0 dB | 0.86138 → 0.86071 | 0.79152 → 0.79612 |

## Simulated rough vocals

Every twentieth MIR-1K clip in filename order (50 clips). Reference-locked amplitude modulation introduces period doubling (`f0/2`) or tripling (`f0/3`) while retaining the original target pitch. Targeted error counts predictions within 100 cents of `f0/2` or `f0/3`; pitch accuracy counts predictions within 50 cents of the target. Both denominators include all eligible reference-voiced frames, including missed detections. This verifies the simulated mechanism used in training and does not by itself prove universal resolution on every natural rough vocal recording.

### HSPE

| Condition | Frames | Targeted error ↓ | Pitch accuracy ↑ |
|:--|--:|--:|--:|
| clean | 27,237 | — | 91.41% → 91.50% |
| p2_m0.15 (−22 dB) | 27,237 | 25.63% → 0.13% | 65.38% → 91.63% |
| p2_m0.25 (−18 dB) | 27,237 | 68.73% → 0.21% | 22.75% → 90.99% |
| p3_m0.20 (−20 dB) | 27,237 | 15.28% → 0.01% | 75.63% → 91.81% |
| p3_m0.30 (−16 dB) | 27,237 | 55.22% → 0.65% | 36.13% → 91.30% |
| p3_hiF0 (f0 ≥ 320 Hz) | 4,743 | 72.09% → 0.00% | 22.52% → 94.71% |

### HSPE-Fast

| Condition | Frames | Targeted error ↓ | Pitch accuracy ↑ |
|:--|--:|--:|--:|
| clean | 27,237 | — | 91.02% → 90.92% |
| p2_m0.15 (−22 dB) | 27,237 | 23.79% → 0.35% | 66.42% → 90.74% |
| p2_m0.25 (−18 dB) | 27,237 | 66.24% → 2.66% | 24.78% → 87.91% |
| p3_m0.20 (−20 dB) | 27,237 | 2.76% → 0.35% | 87.53% → 90.58% |
| p3_m0.30 (−16 dB) | 27,237 | 52.30% → 6.06% | 38.55% → 84.07% |
| p3_hiF0 (f0 ≥ 320 Hz) | 4,743 | 48.01% → 1.41% | 45.96% → 91.76% |

## Held-out natural rough & expressive vocals

Evaluated on strictly held-out validation singers (disjoint from training and calibration; consensus reference labels at threshold `0.5`, [natural.json](natural.json)). Note the trade-off on VocalSet `vocal_fry`, where true subharmonic vocal fry can resemble period-2 roughness:

| Subset (held-out validation) | Clips | Trusted voiced frames | HSPE (v1.0 → v1.1) | HSPE-Fast (v1.0 → v1.1) |
|:--|--:|--:|--:|--:|
| VocalSet `vocal_fry` | 21 | 19,054 | 0.9794 → 0.9709 | 0.9760 → 0.9625 |
| VocalSet `lip_trill` | 21 | 4,098 | 0.9618 → 0.9642 | 0.9623 → 0.9603 |
| GTSinger `Pharyngeal` | 33 | 25,900 | 0.9961 → 0.9960 | 0.9943 → 0.9952 |

## Stateful causal streaming parity (`HSPE-Fast`)

Previously, `HSPEStream` reset the causal GRU hidden state to zero after trimming its rolling audio buffer. The v1.1.0 `hspe_fast.onnx` graph carries committed GRU activations across the retained 63-frame context window (`stream_left_frames = 63`) and continues from the final committed hidden state while discarding provisional lookahead states (`40 ms` lookahead at 16 kHz).

- **Fixed 10 ms live chunks** (10 systematic MIR-1K vocals, 3,907 frames, 1 AMD Ryzen 5 5600 core; processing time excludes capture, lookahead, and device I/O; [live.json](live.json)):
  - Pre-state export: `22` voicing disagreements vs. batch, `4.49 ms` median / `4.58 ms` p95 per 10 ms chunk.
  - **v1.1.0 stateful export:** **`0` voicing disagreements**, **`2.63 ms` median / `2.68 ms` p95** (`2.72 ms` p99, `0` chunks > 10 ms).
- **Irregular chunks** (50 full MIR-1K vocals, 39,312 frames; [parity.json](parity.json)):
  - **`0` voicing disagreements**, **`0` raw or voiced pitch differences > 50 cents**, max absolute confidence gap **`1.25 × 10⁻⁶`** (`3.08 ms` p95 push time).
- **ONNX Runtime contract:** Direct batch consumers should request outputs `["pitch", "confidence"]` by name; `history` defaults to an empty sequence via an overridable initializer (ONNX Runtime prints an expected graph notice about this intentional override). Older v1.0.0 graphs remain supported by `hspe` 1.1.0 without cross-trim state carry.

## Single-core throughput and alignment

Median of five interleaved rounds per model, pinned to one AMD Ryzen 5 5600 core, 10 seconds of input per round, fresh processes. Chirp offsets measure frame alignment on the benchmark probe, not streaming lookahead (the `<109 Hz` band returns no valid estimate for either version).

| Model | Real-time multiplier (v1.0 → v1.1) | Mid-band offset (ms) | High-band offset (ms) |
|:--|--:|--:|--:|
| HSPE | 65.25× → **65.38×** ([speed.json](speed.json)) | 2.43 → **2.00** | 1.54 → **1.34** |
| HSPE-Fast | 268.15× → **267.97×** (`264.88×` vs. `264.67×` stateful retest, [speed-stateful.json](speed-stateful.json)) | 10.23 → **9.31** | 5.10 → **4.46** |

## Artifacts & checksums

- [SHA256SUMS](SHA256SUMS) · [MANIFEST.json](MANIFEST.json)
- Pitch-benchmark v2.1: [pitch-offline.json](pitch-offline.json) · [pitch-fast.json](pitch-fast.json) · [state-only.json](state-only.json)
- Singing & roughness: [mir-paired.json](mir-paired.json) · [stress-release.json](stress-release.json) · [stress-v1.1.0.json](stress-v1.1.0.json) · [natural.json](natural.json)
- Streaming & throughput: [live.json](live.json) · [parity.json](parity.json) · [speed.json](speed.json) · [speed-stateful.json](speed-stateful.json)

The original research and non-commercial evaluation restrictions on the pretrained weights still apply.
