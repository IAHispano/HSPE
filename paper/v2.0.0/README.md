# HSPE v2.0.0 Release Notes

**Release pair:**
- `v2.0.0/hspe_offline.onnx` (`v2_clean_flagship`, `1,115,227` params, `6.58 MB`, `62.0 ± 0.7× RT` single-core Ryzen 5 5600)
- `v2.0.0/hspe_fast.onnx` (`hspe_v2_fast`, `122,395` params, `0.96 MB`, `277.2 ± 0.5× RT`, `40 ms` causal lookahead, stateful GRU history)

Root `v1.0.0` weights and `v1.1.0/` weights remain untouched on Hugging Face (`IAHispano/HSPE`) so older clients stay compatible.

---

## What Changed in V2

1. **Ablated, simpler architecture (`A0 → A1 → A2 → C1 → V2`):** Removed temporal FiLM, bilinear `Resize` upsampling (replaced with learned $4\times$ 1D PixelShuffle), absolute dBFS inputs, and all six hand-crafted spectral voicing heuristics (`flatness`, sub-band ratios, logit margin, octave/fifth competition, global phase coherence). Lowered the runtime silence floor from `1e-3` (`-60 dBFS`) to `1e-5` (`-100 dBFS`), fixing V1's `3.50 pp` quiet-clip drop on `OSFGlottis` (`0.9516` identity vs `0.9516` level) and eliminating V1's `0.50–0.82` confidence collapse across a `-40 dB` input sweep (`< 0.011 c` pitch / `< 0.0001` conf drift offline; `< 0.015 c` / `< 0.0009` fast above the `1e-7` numerical floor).
2. **Sub-millisecond all-band chirp alignment (`0.96 ms`) at zero inference cost:** Training offline HSPE from scratch with exact frame-center-preserving time-reversal KL regularization on clean audio ($\lambda_{\mathrm{sym}} = 0.50$) cuts maximum anechoic chirp lag more than $2\times$ below V1.1 (`2.00 ms` across 2 bands → **`0.96 ms`** across **all 3 bands**: `0.60 ms` bass `33–109 Hz`, `0.96 ms` mid `109–361 Hz`, `0.51 ms` high `361–1200 Hz`) without hurting reverberation tracking (`room = 0.8671`, `scene+room+mic = 0.6984`).
3. **Statistically significant Pareto upgrade for causal `HSPE-Fast`:** Extending causal peak-RMS memory from `0.64 s` to `1.28 s` (`stream_left_frames = 151`) and distilling from a frozen high-capacity V2 offline teacher (`Dual-Phase 160`, `1.73M` params) lifts `HSPE-Fast` by **`+0.61 pp`** (`[+0.25, +1.06]`, 20,000 paired bootstrap draws) on `pitch-benchmark` (`0.8116 → 0.8177`), lifts `Clean` past SwiftF0 (`0.9502` vs `0.9486`), lifts zero-shot `MIR-1K` by **`+1.54 pp`** (`0.8775 → 0.8929`, `+2.45 pp` at `0 dB`), shrinks binary size (`0.97 → 0.96 MB`), and speeds up single-core CPU throughput (`268.0× → 277.2× RT`) with **`0 / 39,312`** streaming-versus-batch disagreements (`max_confidence_gap = 1.43e-6`).
4. **High-$F_0$-gated subharmonic roughness augmentation:** Gating period-2/3 modulation above `270–280 Hz` keeps simulated high-note $f_0/3$ drops under `1%` (`0.82%` offline, `0.59%` fast, vs `72.09% / 48.01%` in V1.0) and recovers `+0.41 pp` on held-out `VocalSet vocal_fry` for `HSPE-Fast` (`0.9625 → 0.9666`), while holding `GTSinger Pharyngeal` at `0.9967 / 0.9956`.

---

## Summary Metrics

| Model | `pitch-benchmark` v2.1 ↑ [95% CI] | vs V1.1 [95% CI] | Def@0.5 ↑ | Clean ↑ | Room ↑ | S+R+M ↑ | `<10c` ↑ | MIR-1K ↑ (`0 dB`) | Chirp Lag ↓ | ONNX | 1-Core CPU ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HSPE (V2)** | **0.8295** [0.816, 0.842] | +0.49 `[−0.02, +1.09]` | **0.8270** | **0.9506** | **0.8671** | **0.6984** | **74.6%** | **0.9234** (0.8748) | **0.96 ms** (3/3) | 6.58 MB | 62.0 ± 0.7× |
| HSPE V1.1 | 0.8247 [0.811, 0.837] | ref | 0.8219 | 0.9421 | 0.8664 | 0.6962 | 75.6% | 0.9144 (0.8607) | 2.00 ms (2/3) | 4.49 MB | 65.4× |
| **HSPE-Fast (V2)** | **0.8177** [0.805, 0.830] | **+0.61** `[+0.25, +1.06]` | **0.8152** | **0.9502** | **0.8656** | **0.6788** | **71.9%** | **0.8929** (**0.8206**) | **9.02 ms** (2/3) | **0.96 MB** | **277.2 ± 0.5×** |
| HSPE-Fast V1.1 | 0.8116 [0.798, 0.824] | ref | 0.8116 | 0.9473 | 0.8563 | 0.6668 | 71.6% | 0.8775 (0.7961) | 9.31 ms (2/3) | 0.97 MB | 268.0× |

Full methodology, controlled ablations, negative results, and per-corpus tables are documented in [paper/manuscript/hspe_paper.pdf](../manuscript/hspe_paper.pdf). Verify all file digests with `(cd paper/v2.0.0 && sha256sum -c SHA256SUMS)`.
