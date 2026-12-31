# HSPE v2.1.0

A loud passage could suppress detection of quieter notes elsewhere in a recording. Offline now runs the rolling window and crossfade inside the ONNX graph. Fast carries recurrent state through the file and streaming APIs. Use Fast for live audio and call `flush()` at the end of each stream. Its 40 ms lookahead excludes computation, resampling and device buffering.

## Local evaluation

| Pitch F1 within 50 cents | Offline 2.0.1 | Offline 2.1.0 | Fast 2.0.1 | Fast 2.1.0 |
|---|---:|---:|---:|---:|
| pitch-benchmark v2.1 | 0.8304 | 0.8304 | 0.8174 | 0.8156 |
| Same benchmark at confidence 0.5 | 0.8295 | 0.8295 | 0.8158 | 0.8153 |
| MIR-1K, four conditions | 0.9218 | 0.9218 | 0.8923 | 0.8927 |
| First quiet 20 seconds | 0.9297 | 0.9297 | 0.9332 | 0.9408 |
| Loud middle 20 seconds | 0.9486 | 0.9486 | 0.9319 | 0.9406 |
| Last quiet 20 seconds | 0.9323 | 0.9323 | 0.9252 | 0.9375 |

All 90 cells per model completed. The benchmark selects a confidence threshold using its calibration split (0.45 Offline, 0.425 Fast). The paired Fast change was −0.18 percentage points, with a 95% bootstrap interval of [−0.38, +0.01] across 20,000 draws. MIR-1K averages 1,000 clips under clean, +10, +5 and 0 dB accompaniment at threshold 0.5. We resampled the same clips across conditions for 5,000 paired draws. Fast changed by +0.04 points [−0.07, +0.16]. These results informed development and do not establish an accuracy gain.

The final three rows describe a separate diagnostic. We repeated the same labeled 20-second excerpt from each of ten corpora at −15, 0 and −15 dB. Each tracker received one uninterrupted minute. We excluded seven hops on either side of joins, scored at 0.5 and averaged across corpora. The original v2.0.0 graphs run in a single pass scored 0.5403 Offline and 0.7580 Fast in the final section. See Appendix B of the [paper](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf).

## Streaming and speed

Fast agreed with file inference on all 39,312 voicing decisions in 50 MIR-1K clips. No raw pitch difference exceeded 50 cents. Push calls took 5.6 ms at the 95th percentile with 160–1,600 sample blocks at 16 kHz. This measures processing time. It excludes lookahead and device latency. A separate ten-minute check repeated one validation minute per corpus across five corpora.

Five interleaved file benchmarks on one AMD Ryzen 5 5600 core gave median throughput of 51.4× real time Offline and 268.2× Fast. The same runner with v2.0.1 windowing gave 49.6× and 154.1×. File throughput does not predict microphone latency.

## Model selection and limits

- Offline keeps v2.0.0 parameters. A retrained candidate scored 0.8222 and was discarded. The shipped graph needs ONNX Loop support. The PyTorch network processes one window. Starting a new file shifts the window boundaries and can change voicing near cuts.
- Fast started at the original 100th epoch, then trained for 12 epochs with clipped GRU preactivations, nonzero initial states and distillation from the retrained Offline candidate. We retained the calibration fit from this stage for 200 additional updates on sustained tones and training-split audio with frozen batch normalization statistics. The replay procedure is in [refine_tones.py](https://github.com/IAHispano/HSPE/blob/main/scripts/refine_tones.py).
- At threshold 0.5, Fast correctly voiced and tracked 74.47% of pure sine frames, 97.01% with four partials and 99.85% with eight. The hotfix scored 46.40%, 99.78% and 97.12%. The grid uses four-second notes from MIDI 36 to 84 in steps of two, with amplitude 0.25 divided by harmonic index. This small development check cannot predict performance on arbitrary instruments.

[Evaluation data](https://github.com/IAHispano/HSPE/blob/main/paper/v2.1.0/evaluation.json) uses cand/new for v2.1.0 and v201/old for the hotfix. Condition pairs list hotfix then candidate. Tone arrays give voiced fraction, raw pitch hit fraction and joint hit fraction.

## Verification

Run from the source checkout after installing dependencies. The release includes two ONNX graphs and two PyTorch checkpoints. Code is MIT licensed. The [model card](https://huggingface.co/IAHispano/HSPE) describes the separate research and non-commercial evaluation terms for the weights.

```bash
hf download IAHispano/HSPE --include "v2.1.0/*.onnx" "v2.1.0/*.pt" --local-dir paper
(cd paper/v2.1.0 && sha256sum -c SHA256SUMS)
python tests/test_trained.py -v
python -m scripts.validate_stream paper/v2.1.0/hspe_fast.onnx dataset/independent/MIR-1K/Wavfile --stride 20 --out stream.json
```
