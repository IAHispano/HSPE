# HSPE (Harmonic-Spectral Pitch Estimation) — Research & Architecture Design

> Goal: Design, train, and benchmark a standalone next-generation neural fundamental frequency ($F_0$) and voicing-confidence estimator that pushes state-of-the-art pitch accuracy across speech, singing, and music while running at extreme single-core CPU speed.

---

## 1. Landscape of Pitch Detection Algorithms

### 1.1 Published Multi-Corpus Benchmark Comparison

Standard evaluation spans **10 diverse corpora** (7 speech: `APLAWD`, `AVID`, `FDA`, `KEELE`, `OSFGlottis`, `SVD`, `SpeechSynth`; 1 solo singing: `Vocadito`; 2 music/instruments: `URMP`, `Bach10Synth`) across **8 degraded acoustic conditions** (`2×2×2` factorial of `scene` noise/babble/music, `room` real RIRs, and `mic` bandpass/delay, all level-normalized; clean excluded from headline score). CPU throughput is measured pinned to **1 CPU core** (`OMP_NUM_THREADS=1`).

| Tracker | Paradigm | Params | Overall F1@50c ↑ | Voicing F1 ↑ | Clean ↑ | Room ↑ | Scene ↑ | S+R+M ↑ | Vocadito (Sing) ↑ | URMP (Hi-Reg) ↑ | `<10c` ↑ | Oct Up/Dn ↓ | Align (ms) ↓ | 1-Core CPU Speed ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SwiftF0** | Multi-res log-STFT + Learned Harmonic Comb CNN | **14.4k** | **0.781** | 0.844 | **0.949** | 0.784 | **0.754** | **0.628** | 0.847 | **0.838** | 67.7% | **0.34 / 0.42%** | 0.92 | **179.6× RT** |
| **RMVPE** | 128-Mel + Deep 2D U-Net + BiGRU (360 bins) | ~90M | 0.768 | 0.837 | 0.943 | **0.786** | 0.749 | 0.591 | **0.862** | 0.689 | **68.5%** | 0.76 / 0.52% | **0.30** | 13.6× RT |
| **FCPE** | 128-Mel + LynxNet/Conformer-LocalAttn (360 bins) | ~4M | 0.728 | 0.812 | 0.935 | 0.744 | 0.716 | 0.513 | 0.786 | 0.763 | 66.0% | 0.73 / 1.02% | 1.34 | 27.8× RT |
| **TorchCREPE / CREPE** | Raw waveform 6-layer CNN (frame-wise) | 22M | 0.691 | 0.781 | 0.914 | 0.697 | 0.670 | 0.493 | 0.789 | 0.750 | 63.9% | 0.97 / **0.18%** | 0.79 | 0.4× RT |
| **PESTO** | VQT/CQT + Shift-equivariant Toeplitz CNN (SSL) | ~29k | 0.680 | **0.850** | 0.868 | 0.674 | 0.663 | 0.485 | 0.759 | 0.747 | 38.3% | 3.39 / 0.80% | 2.34 | 20.0× RT |
| **SHS** | Classical Subharmonic Summation (log-freq) | 0 | 0.657 | 0.773 | 0.894 | 0.675 | 0.606 | 0.454 | 0.706 | 0.745 | 58.7% | 1.43 / 1.65% | 0.41 | 1080× RT |
| **Praat / RAPT** | Classical Autocorrelation / NCCF + DP | 0 | 0.651 / 0.640 | 0.815 | 0.925 | 0.706 | 0.557 | 0.416 | 0.696 | 0.652 | 57.1% | 0.40 / 4.47% | **0.01** | 525–1277× RT |
| **HarmoF0** | Log-spec + Multi-rate Harmonic Dilated Conv | ~260k | 0.639 | 0.727 | 0.843 | 0.680 | 0.580 | 0.452 | 0.717 | 0.742 | 55.7% | **0.15** / 1.27% | 4.11 | 4.1× RT |
| **SWIPE / Harvest / DIO** | Sawtooth comb / WORLD DSP / StoneMask IF | 0 | 0.610–0.560 | 0.71–0.78 | 0.880 | 0.637 | 0.563 | 0.404 | 0.695 | 0.674 | 56.2% | 0.64 / 0.68% | 0.05–0.21 | 18–212× RT |
| **PENN / BasicPitch / pYIN** | FCNF0++ / HCQT note CNN / HMM-YIN | 0–13M | 0.560–0.506 | 0.66–0.78 | 0.854 | 0.645 | 0.513 | 0.422 | 0.653 | 0.798 | 52.2% | 0.54 / 1.79% | 0.8–11.5 | 4.7–60× RT |

---

### 1.2 Algorithmic Lessons Across Paradigms

1. **Classical DSP (SHS, SWIPE, StoneMask/DIO, Praat, RAPT, YIN/pYIN)**
   - **Strengths to retain:**
     - **Log-frequency shift invariance (SHS):** Harmonic $k$ of $f_0$ lies at constant log-frequency offset $+\log_2 k$ regardless of fundamental frequency.
     - **Positive-harmonic + negative-valley templates (SWIPE):** Checking *peaks* at integer multiples $k f_0$ AND *valleys* at half-integer frequencies $(k + 0.5) f_0$ decisively separates $f_0$ from subharmonics $f_0/2$ and overtones $2 f_0$.
     - **Instantaneous Frequency & Phase Coherence (StoneMask, reassigned spectrograms):** Complex phase advance $\partial\phi/\partial t$ resolves sub-bin pitch to `<5c` precision and distinguishes phase-coherent tonal harmonics from random-phase noise and late reverberation.
     - **Zero-lag window symmetry:** Centered windows achieve `<0.2 ms` temporal alignment.
   - **Limitations:** Classical DSP collapses under background scene noise (`-0.31` to `-0.39` F1) and reverberation (`-0.17` F1) and suffers high octave-down error (`4–7%`).

2. **Frame-Wise Waveform & CQT Networks (CREPE, PENN, SPICE, PESTO, FrCN)**
   - **Strengths to retain:**
     - **Explicit spectral flatness for voicing (PESTO, `0.850` Voicing F1):** Combining spectral flatness ($\exp(\text{mean}(\log E)) / \text{mean}(E)$) with compact energy features yields superior voiced/unvoiced discrimination.
     - **Shift-equivariant frequency convolutions:** Pitch equivariance prevents register overfitting and supports compact parameter budgets.
   - **Limitations:** Frame-independent models cannot bridge noise transients, breathy dips, or reverberant tails, leading to octave jumps and coarse `<10c` precision.

3. **Heavy Spectrogram + Sequence Models (RMVPE ~90M, FCPE ~4M)**
   - **Why RMVPE remains competitive on singing (`Vocadito 0.862`), speech, `room` (`0.786`), `<10c` (`68.5%`), and alignment (`0.30 ms`):**
     1. Long-range temporal context (5-level U-Net + BiGRU) resolves pitch across reverb decay, plosives, and breathy singing.
     2. Fine 20-cent bin spacing (360 bins) improves `<10c` micro-pitch fidelity.
     3. Vocal/singing training coverage.
   - **Structural bottlenecks:**
     - Mel spectrograms break harmonic shift-equivariance (linear below 1 kHz, logarithmic above 1 kHz), wasting tens of millions of parameters re-learning harmonic combs at every pitch.
     - Flattening frequency early (FCPE) degrades severely under simultaneous noise, room reverb, and microphone coloration (`0.513` F1).
     - Upper-register collapse above ~1040 Hz (`URMP 0.689`), slow CPU inference (`13.6× RT`), 180 MB weights, and non-streaming bidirectional recurrence.

4. **Compact Multi-Resolution Log-Frequency CNNs (HarmoF0, SwiftF0)**
   - Multi-resolution STFT warped onto a shared log-frequency grid, prime-harmonic dilations, even-symmetric temporal convolutions (`TimeSymConv`), and Platt-calibrated correctness (`Pr(voiced ∧ |err| ≤ 50c)`) achieve strong overall accuracy at extreme speed (`179.6× RT`), but hit clear architectural ceilings in frequency resolution, phase awareness, temporal receptive field, confidence modeling, and singing coverage.

---

## 2. Design Objectives for HSPE

1. **Native `100 Hz` (`hop = 160` @ `16 kHz` = `10 ms`) temporal grid** with centered analysis frames. Measure timing errors on trained weights.
2. **Full 6-octave single-pass coverage (`32.7–2134 Hz`, C1–C7+)** with near-zero octave-up/octave-down collapse, eliminating multi-pass high-register workarounds or post-hoc heuristic repair stages.
3. **Sub-10-cent micro-pitch precision** across expressive vibrato, glissandi, breathy vocals, falsetto, whistle register, bass/glottal fry, and missing-fundamental timbres.
4. **Calibrated continuous voicing/correctness confidence** suitable for both hard V/UV thresholding and continuous prosody conditioning.
5. **Separate self-contained float32 ONNX exports** (opset 18)
   - **Offline flagship (`tcn_bigru`, 586k params, 4.49 MB):** Selected over `tcn_bigru_sym` in our pre-registered 6-run singer-disjoint study (`+0.549 pp`, 95% CI `[+0.325, +0.819] pp`, `65.7× RT` on 1 CPU core).
   - **Causal low-latency streaming (`tcn_realtime_v2`, 122.8k params, 0.97 MB):** Bounded `40 ms` total lookahead (`9/9` ONNX `Pad→Conv` fused, causal `1×64` GRU, `270.6× RT` on 1 CPU core).

---

## 3. Six Architectural Breakthroughs in HSPE

| # | Bottleneck in Prior Trackers | HSPE Solution | Target Impact |
|---|---|---|---|
| **1** | Coarse non-integer log-frequency grid (`70c/bin`) introduces harmonic dilation rounding errors; Mel breaks shift equivariance. | **Exact integer-BPO log-frequency grid** (`B = 36` or `48` bins/oct → `33.3c` or `25c/bin`) + **Exact-Slice Harmonic & Inter-Harmonic Valley Stacking** (`h ∈ {0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8}`) with `0.0–2.2c` alignment. Backbone runs only on the 6-octave pitch range (`32.7–2134 Hz`). | Higher `<10c` precision, sharp octave/subharmonic rejection, lower compute per pitch bin. |
| **2** | Magnitude-only spectrograms discard phase, limiting sub-bin pitch resolution and tonal-vs-reverb separation. | **Shift-Equivariant Complex Phase Coherence & Instantaneous Frequency Deviation (IFD)** via rotated adjacent cross-spectrum (`conj(S[t-1]) · S[t] · exp(-i 2π f_r H / sr)`, zero `atan2` ops) + per-frame RMS-normalized gain-invariant log-magnitude. | Direct sub-bin pitch gradient (`<10c` vibrato) and strong robustness under `room` and `scene` noise. |
| **3** | Short temporal receptive field (`±96 ms`) cannot reject long reverb tails or bridge noise bursts. | **NCHWc-ReLU Multi-Scale Dilated Harmo-Temporal TCN** (`±600 ms` offline `TimeSym` / `-1120/+30 ms` causal realtime) + **Strategic Mid-Backbone Temporal FiLM** + longer training chunks (`1.6 s` + `2.0 s` RIR pre-context). Optional `FrequencySubsampleBiGRU` ablation included. | Major gains on `room`, `scene+room`, and `scene+room+mic` without losing CPU speed. |
| **4** | `Gather`-based framing and non-fusible activations bottleneck single-core CPU ONNX inference. | **Exact hop-multiple STFT windows `(480, 960, 1920)` = `(3, 6, 12) × 160`** with zero-Gather sequential `Reshape + Concat`, 2-stage Cooley-Tukey factored DFT, and pure `ReLU` 2D blocks fusing into AVX2 `Conv2d_nchwc`. | `71.9× RT` offline and `96.4× RT` realtime on 1 CPU core (5–8× faster than RMVPE). |
| **5** | Minimal confidence heads discard distributional and acoustic voicing cues. | **Distribution-Aware Multi-Cue Confidence Head**: pitch-distribution attention-pooled features + entropy + peak margin + octave/fifth competition overlap + spectral flatness + energy-weighted phase coherence + multi-band loudness → multi-scale 1D temporal head predicting Platt-calibrated `correctness` + auxiliary `voicing`. | High Voicing F1 and tighter precision-recall trade-off across noisy conditions. |
| **6** | Training data blind spots in singing voice, extreme registers, standalone room reverb, and missing-fundamental timbres. | **Strictly Leak-Free Multi-Domain Corpus** (speech + EGG, 4-way consensus-labeled `VocalSet` & `GTSinger`, exact-F0 `SynthSing`, `MDBStemSynth`, `NSynth`) + exact resampling pitch-shift (`α ∈ [0.72, 1.42]`) + complete `2³` degradation matrix + fundamental-removal HPF, saturation, and MP3 codec stressors. | Strong generalization across speech, singing, instruments, and all acoustic degradations with zero eval leakage. |

---

## 4. Architecture Diagram (`HSPE-TCN`)

```text
16 kHz Mono Audio (hop = 160 = 10 ms native 100 Hz)
   │
   ├─► 3-Window Factored Complex STFT (480, 960, 1920 = 30, 60, 120 ms; zero-Gather framing)
   │     ├─► RMS-Normalized Gain-Invariant Log-Magnitude warped onto Log-Freq Grid (B = 36 or 48)
   │     ├─► Shift-Equivariant Rotated Cross-Spectrum Phase Coherence & IFD (Re/Im, zero atan2)
   │     └─► Acoustic Aux Cues: Multi-Band Loudness, Spectral Flatness, Energy-Weighted Phase Coherence
   │
   ├─► Exact-Slice Harmonic & Inter-Harmonic Valley Stack (0.0-2.2c alignment)
   │     h ∈ {0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8} → cropped to F_pitch (32.7-2134 Hz, 217 or 289 bins)
   │
   ├─► Stem (1×1 Conv + BN + ReLU, C = 24 or 32)
   │
   ├─► 6 × NCHWc-ReLU Factorized Harmo-Temporal Residual Blocks
   │     • Freq conv: local (k = 5/7) + octave/sub-octave dilations (d = ±1, 2 octaves)
   │     • Time conv: multi-scale dilations (d = 1, 2, 4, 8; TimeSym offline / Causal realtime)
   │     • Strategic mid-backbone Temporal Context FiLM
   │     • Optional FrequencySubsampleBiGRU ablation module
   │
   ├─► Pitch Head: 1×1 Conv → logits [F_pitch, T] → 3-bin local log-Hz softmax decoding
   │     Loss: Exact 2-Bin Linear-Interp CE + Differentiable Fine Cents Huber + Δlog(F0) Velocity
   │
   └─► Multi-Cue Confidence Head:
         [p-Attention Features, Max Features, Entropy, Peak Margin, Octave/Fifth Competition,
          Spectral Flatness, Phase Coherence, Band Loudness]
         → Multi-scale 1D Temporal Conv → Platt-Calibrated Correctness + Aux Voicing
```

---

## 5. Controlled Ablation & Training Protocol

The convolutional path to the offline confidence output depends on 36 frames from the stem and main convolutions, 8 more from the FiLM branch, 10 from the confidence head and 6 from the longest STFT on each side. The causal model needs 108 frames of neural history and 4 frames for the analysis window and phase difference. Its centered window reads up to 30 ms ahead. The streaming API buffers 4 complete hops before releasing a frame. The bidirectional GRU uses the entire input window.

The original BiGRU has independent parameters for each direction. For the full offline model, let `R` reverse the frame axis and `G` denote the BiGRU. The recurrent block now projects `(G(x) + R(G(R(x)))) / 2`. This operation commutes with time reversal. Both orientations share the same parameters and run in a single batch. Only the recurrent stage processes the two orientations. The frontend, convolutional backbone and output heads run once.

The architecture preserves the original 10 ms timestamps. A reversal test on features checks symmetry. Chirp tests on waveforms separately measure timing, which can still vary with pitch, window boundaries and estimation errors. The realtime variant uses a causal convolutional stack without a recurrent block.

The training loader excludes duplicate audio and reserves separate calibration and validation recordings. Batch normalization statistics use only training examples. The five ablations share a validation split and augmentation seed.

1. **Ablation Ladder** (35 epochs × 12k samples each, identical seeds & evaluation protocol):
   - `tcn_offline`: Flagship `HSPE-TCN` (`B = 36`, phase/IFD ON, rich confidence head, full curated corpus)
   - `tcn_bigru`: Dilated TCN vs. TCN + `FrequencySubsampleBiGRU`
   - `tcn_no_phase`: Phase coherence / IFD disabled
   - `tcn_b48`: Finer `B = 48` (`25c/bin`) vs. `B = 36` (`33.3c/bin`)
   - `base_data`: Base speech+music corpus only vs. full curated singing + synthetic corpus
2. **Controlled 6-run selection & final offline fit:** After comparing `tcn_bigru` vs. `tcn_bigru_sym` across 3 paired seeds (`42, 137, 2026`) on audited singer-disjoint splits (`release/DECISION.md`), the winning `tcn_bigru` architecture is trained for 65 epochs (seed 137) with AMP BF16, Warmup+Cosine LR schedule, 13-epoch SWA tail, BN recalibration, Platt confidence calibration, and self-contained opset-18 ONNX export (`release/hspe_offline.onnx`).
3. **Causal Realtime Training (`tcn_realtime_v2`):** Identical singer-disjoint split (`50` epochs, `35%` cold-start utterances, cross-$B$ clean-teacher distillation from offline `HSPE`, `40 ms` bounded lookahead, `9/9` ONNX `Pad→Conv` fusion), achieving **`0.8100` Pitch F1** (`10–1–0` dominance) at **`270.6× RT`** (`release/hspe_realtime.onnx`, `0.97 MB`).
