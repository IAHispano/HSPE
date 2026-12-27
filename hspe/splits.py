"""Fixed-split loading and singer-disjoint partition verification utilities for HSPE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .data import AudioDataset, load_corpora

ROLES = ("train", "calibration", "validation")


def load_fixed_splits(
    dataset_root: str | Path,
    split_file: str | Path,
    preset: str = "full",
) -> Tuple[List[Tuple[AudioDataset, float]], List[Tuple[AudioDataset, float]], List[Tuple[AudioDataset, float]]]:
    """Load exact pre-audited train/calibration/validation clip IDs from a JSON split file."""
    spec = json.loads(Path(split_file).read_text())
    missing_roles = [r for r in ROLES if r not in spec]
    if missing_roles:
        raise ValueError(f"Split file {split_file} missing roles: {missing_roles}")

    parts = []
    seen_per_corpus: Dict[str, set[int]] = {}
    for role in ROLES:
        group = load_corpora(dataset_root, preset=preset)
        role_map = spec[role]
        for ds, _weight in group:
            if ds.name not in role_map:
                raise ValueError(f"Split file {split_file} missing corpus {ds.name!r} in role {role!r}")
            ids = [int(i) for i in role_map[ds.name]]
            if not ids:
                raise ValueError(f"Split file {split_file} has empty list for {role}/{ds.name}")
            valid = set(ds.indices)
            unknown = set(ids) - valid
            if unknown:
                raise ValueError(f"Split file {split_file} has unknown clip IDs for {ds.name}: {sorted(unknown)[:5]}")
            if len(ids) != len(set(ids)):
                raise ValueError(f"Split file {split_file} contains duplicate clip IDs in {role}/{ds.name}")
            prev = seen_per_corpus.setdefault(ds.name, set())
            overlap = prev.intersection(ids)
            if overlap:
                raise ValueError(
                    f"Split file {split_file} leaks clip IDs across splits in {ds.name}: {sorted(overlap)[:5]}"
                )
            prev.update(ids)
            ds.indices = ids
        parts.append(group)

    return parts[0], parts[1], parts[2]
