# HSPE — Harmonic-Spectral Pitch Estimation

[![PyPI](https://img.shields.io/pypi/v/hspe?color=2563EB&logo=pypi&logoColor=white)](https://pypi.org/project/hspe/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-IAHispano%2FHSPE-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/IAHispano/HSPE)
[![Technical Paper](https://img.shields.io/badge/Paper-Technical%20PDF-1B4F72)](https://github.com/IAHispano/HSPE/blob/main/paper/manuscript/hspe_paper.pdf)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-0E8A7D)](https://github.com/IAHispano/HSPE/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/IAHispano/HSPE)

HSPE estimates pitch and voicing confidence every 10 ms in a single voice or instrument. Both models run on a CPU with ONNX Runtime. Use **HSPE** for files and **HSPE-Fast** for live audio with 40 ms of lookahead.

## Quick start

```bash
pip install -U hspe
hspe input.wav --out pitch.csv
```

The first call downloads the [versioned weights](https://huggingface.co/IAHispano/HSPE/tree/main/v2.1.0). For offline use, pass a local ONNX path to `HSPE`. Inference requires neither PyTorch nor a GPU.

```python
import soundfile as sf
from hspe import HSPE

audio, rate = sf.read("input.wav", dtype="float32")
model = HSPE.from_pretrained("offline", device="cpu")
result = model.detect(audio, sample_rate=rate)
pitch = result.voiced_pitch(0.5)  # Hz, with zero for unvoiced frames
```

Use `result.timestamps` for time in seconds and `result.confidence` for the score at each frame.

### Streaming

```python
from hspe import HSPE

stream = HSPE.from_pretrained("fast", device="cpu").stream()
for block in audio_blocks:  # consecutive mono samples at 16 kHz
    frames = stream.push(block, sample_rate=16000)
    consume(frames.timestamps, frames.voiced_pitch(0.5))
tail = stream.flush()
consume(tail.timestamps, tail.voiced_pitch(0.5))
```

Use one stream per source. Keep its sample rate fixed until `flush()`, which returns the remaining frames and resets the stream. Device buffering and computation add to the 40 ms lookahead.

## Choosing a model

| v2.1.0 | ONNX size | Pitch F1 | MIR-1K F1 | CPU file throughput |
|---|---:|---:|---:|---:|
| HSPE Offline | 6.58 MB | 0.8304 | 0.9218 | 51.4× real time |
| HSPE-Fast | 0.96 MB | 0.8156 | 0.8927 | 268.2× real time |

Pitch F1 counts estimates within 50 cents on a local run of pitch-benchmark v2.1 across ten corpora and 90 cells per model. MIR-1K averages four accompaniment conditions. Throughput is the median of five runs on one Ryzen 5 5600 CPU core.

### Long recordings

Offline embeds overlapping windows in the ONNX graph to protect quiet passages from changes in loudness elsewhere. The runtime must support `Loop`. Fast carries recurrent state across blocks. In a 50-clip check, streaming and file inference agreed on all 39,312 voicing decisions.

Context still matters. In a separate test of 20 excerpts, SwiftF0 led on clean audio. Offline led overall with noise, room and microphone effects, but its noisy speech F1 fell from 0.7465 to 0.6782 when ten clips were joined. Fast scored 0.7349 on that joined speech. See Appendix C for the full comparison.

## Research and reproduction

- [Technical paper](paper/manuscript/hspe_paper.pdf) — architecture, ablations and release evaluations
- [v2.1.0 release notes](paper/v2.1.0/README.md) — verification commands, checksums and limitations
- [Short and long audio results](paper/v2.1.0/length_comparison.json) — clip IDs, model hashes and scores
- [Original training commands](paper/v2.0.0/training.md) and [v2.0.0 results](paper/v2.0.0/README.md)

## License & Citation

- **Source code (`hspe/`, `scripts/`, `tests/`):** [MIT License](https://github.com/IAHispano/HSPE/blob/main/LICENSE).
- **Pretrained weights (`hspe_offline.{onnx,pt}`, `hspe_fast.{onnx,pt}`):** Released for research and non-commercial evaluation on [Hugging Face](https://huggingface.co/IAHispano/HSPE); see [paper/MODEL_CARD.md](https://github.com/IAHispano/HSPE/blob/main/paper/MODEL_CARD.md) for dataset provenance and licensing notes.

```bibtex
@misc{aznar2027hspe,
  author       = {Pascal Aznar},
  title        = {{HSPE}: Harmonic--Spectral Pitch Estimation for Degraded Audio and Streaming},
  howpublished = {\url{https://github.com/IAHispano/HSPE}},
  year         = {2027}
}
```
