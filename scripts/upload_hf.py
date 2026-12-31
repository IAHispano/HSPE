"""Upload verified standalone HSPE release artifacts and model card to Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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


def stage_release(release: Path, model_card: Path, paper: Path, stage: Path) -> None:
    """Copy only versioned release files and shared documentation, preserving older weights."""
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", release.name):
        raise ValueError("Expected a versioned release directory")
    folder = stage / release.name
    folder.mkdir()
    required = {f"hspe_{v}.{ext}" for v in ("offline", "fast") for ext in ("pt", "onnx")}
    checksums = release / "SHA256SUMS"
    manifest = json.loads((release / "MANIFEST.json").read_text())
    if set(manifest) != required:
        raise ValueError("Unexpected release manifest contents")
    for line in checksums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in required:
            raise ValueError(f"Invalid release path {name}")
        src = release / name
        if (hashlib.sha256(src.read_bytes()).hexdigest() != digest or
                manifest[name] != {"sha256": digest, "bytes": src.stat().st_size}):
            raise ValueError(f"Checksum mismatch for {src}")
        shutil.copyfile(src, folder / name)
        required.discard(name)
    if required:
        raise ValueError(f"Missing release checksums for {sorted(required)}")
    for name in ("SHA256SUMS", "MANIFEST.json", "README.md"):
        shutil.copyfile(release / name, folder / name)
    shutil.copyfile(paper, stage / "hspe_paper.pdf")
    shutil.copyfile(Path("hspe/predictor.py"), stage / "predictor.py")
    (stage / "README.md").write_text(HF_CARD_FRONTMATTER + model_card.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="IAHispano/HSPE")
    parser.add_argument("--release-dir", type=Path, default=Path("paper/v2.1.0"))
    parser.add_argument("--model-card", type=Path, default=Path("paper/MODEL_CARD.md"))
    parser.add_argument("--paper-pdf", type=Path, default=Path("paper/manuscript/hspe_paper.pdf"))
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--commit-message")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        stage_release(args.release_dir, args.model_card, args.paper_pdf, stage)
        if args.dry_run:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    print(path.relative_to(stage))
            return
        token = args.token_file.read_text().strip() if args.token_file else True
        if not token:
            raise RuntimeError("Empty Hugging Face token file")
        api = HfApi(token=token)
        commit = api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(stage),
            commit_message=args.commit_message or f"Publish HSPE {args.release_dir.name} weights and paper",
        )
        print(f"Uploaded {commit}")


if __name__ == "__main__":
    main()
