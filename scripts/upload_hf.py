"""Upload verified standalone HSPE release artifacts and model card to Hugging Face."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


HF_CARD_FRONTMATTER = """---
license: other
license_name: research-weights-mit-code
tags:
  - audio
  - pitch-estimation
  - f0-extraction
  - speech
  - singing
  - music
  - onnx
  - pytorch
library_name: onnxruntime
pipeline_tag: audio-to-audio
---

"""


def build_hf_readme(model_card_path: Path, has_mir1k: bool, has_paper: bool) -> str:
    body = model_card_path.read_text()
    paper_line = (
        "\n> **Code (MIT):** [GitHub (`IAHispano/HSPE`)](https://github.com/IAHispano/HSPE) · "
        "**Technical Paper:** [HSPE 5-Page Paper (PDF)](hspe_paper.pdf) · "
        "**Benchmark Report:** [pitch-benchmark v2.1](BENCHMARK_REPORT.md) · "
        "**Architecture Selection:** [6-Run Decision](DECISION.md)"
        + (" · **Zero-Shot MIR-1K:** [MIR-1K Report](MIR1K_REPORT.md)" if has_mir1k else "")
        + "\n"
    ) if has_paper else ""
    header_extra = (
        paper_line
        + "\n![HSPE Architecture](figures/fig_hspe_architecture.png)\n"
        + "\n## Quick Start (Standalone ONNX — zero PyTorch required)\n\n"
        "```bash\n"
        "pip install hspe\n"
        "```\n\n"
        "```python\n"
        "from hspe import HSPE\n\n"
        'detector = HSPE.from_pretrained("offline", device="cpu")   # or "fast" (270.6x RT, 40 ms)\n'
        "res = detector.detect(audio_16k, sample_rate=16000, fmin=50.0, fmax=2000.0)\n"
        "voiced_f0 = res.voiced_pitch(0.5)\n"
        "```\n\n"
        "![Speed–Accuracy Pareto Frontier](figures/pareto_speed_accuracy.png)\n\n"
        "![Acoustic Degradation Robustness](figures/condition_robustness.png)\n"
    )
    if has_mir1k:
        header_extra += "\n![MIR-1K Independent Confirmation](figures/mir1k_confirmation.png)\n"
    # Insert quick start + figures right after Section 1
    marker = "\n---\n\n## 2. Benchmark Performance"
    if marker in body:
        body = body.replace(marker, header_extra + marker, 1)
    else:
        body = body + "\n" + header_extra
    return HF_CARD_FRONTMATTER + body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="IAHispano/HSPE")
    parser.add_argument("--release-dir", type=Path, default=Path("paper/release"))
    parser.add_argument("--figures-dir", type=Path, default=Path("paper/figures"))
    parser.add_argument("--model-card", type=Path, default=Path("paper/MODEL_CARD.md"))
    parser.add_argument("--paper-pdf", type=Path, default=Path("paper/manuscript/hspe_paper.pdf"))
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--commit-message", default="Upload verified HSPE & HSPE-Fast ONNX/PyTorch weights, 5-page paper, and reports")
    args = parser.parse_args()

    token = args.token_file.read_text().strip()
    if not token:
        raise RuntimeError("Empty Hugging Face token file")

    api = HfApi(token=token)
    url = api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)
    print(f"[hf] Repo ready: {url}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        # Copy all verified release artifacts
        for item in sorted(args.release_dir.iterdir()):
            if item.is_file():
                shutil.copy2(item, stage / item.name)

        # Copy standalone predictor for zero-friction inference alongside weights
        shutil.copy2(Path("hspe/predictor.py"), stage / "predictor.py")

        # Copy PNG/SVG figures
        fig_dst = stage / "figures"
        fig_dst.mkdir()
        has_mir1k = False
        for ext in ("*.png", "*.svg"):
            for f in sorted(args.figures_dir.glob(ext)):
                shutil.copy2(f, fig_dst / f.name)
                if f.stem == "mir1k_confirmation":
                    has_mir1k = True

        # Copy compiled 5-page paper PDF if present
        has_paper = False
        if args.paper_pdf.is_file():
            shutil.copy2(args.paper_pdf, stage / "hspe_paper.pdf")
            has_paper = True

        # Write Hugging Face README.md model card
        (stage / "README.md").write_text(build_hf_readme(args.model_card, has_mir1k, has_paper))

        commit = api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(stage),
            commit_message=args.commit_message,
        )
        print(f"[hf] Uploaded successfully: {commit}", flush=True)


if __name__ == "__main__":
    main()
