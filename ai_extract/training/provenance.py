"""Immutable dataset identities and shared, disjoint experiment splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Subset

SCHEMA = 1
SPLITS = ("train", "validation", "holdout")


def sha256_file(path: Path) -> str:
    """Hash file bytes without loading an entire detector dataset into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seal_dataset(root: str | Path, *, seed: int, templates: list[str]) -> dict:
    """Seal newly generated files and input-template hashes; refuse resealing."""
    root = Path(root)
    path = root / "dataset.json"
    if path.exists():
        raise FileExistsError(f"Dataset is immutable: {path}; generate a new directory")
    files = {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted(root.rglob("*")) if p.is_file() and p.name != "splits.json"
    }
    payload = {"schema": SCHEMA, "generator": "kast-detector-v2", "seed": seed,
               "files": files, "templates": {str(Path(p).name): sha256_file(Path(p))
                                               for p in sorted(set(templates))}}
    payload["dataset_id"] = _digest(payload)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def dataset_identity(root: str | Path, *, verify: bool = False) -> str:
    """Read a sealed identity; unsealed fixtures are fingerprinted, never trusted by name."""
    root = Path(root)
    path = root / "dataset.json"
    if path.exists():
        data = json.loads(path.read_text())
        identity = data.pop("dataset_id")
        if data.get("schema") != SCHEMA or _digest(data) != identity:
            raise ValueError("Invalid dataset manifest")
        if verify:
            for name, expected in data["files"].items():
                if not (root / name).is_file() or sha256_file(root / name) != expected:
                    raise ValueError(f"Dataset changed after sealing: {name}")
        return identity
    # Supports small user-created fixtures; production generators always seal.
    names = [root / "input_params.csv", root / "spectra/labels.csv"]
    names.extend(sorted((root / "spectra").glob("*.fits")))
    existing = {str(p.relative_to(root)): sha256_file(p) for p in names if p.is_file()}
    if not existing:
        raise FileNotFoundError(f"No dataset at {root}")
    return _digest(existing)


def split_manifest(root: str | Path, *, seed: int = 42, val_ratio: float = 0.2) -> dict:
    """Create once, then validate and reuse a split; a new seed never reshuffles it."""
    root = Path(root)
    identity = dataset_identity(root)
    path = root / "splits.json"
    labels = root / "spectra/labels.csv"
    frame = pd.read_csv(labels if labels.exists() else root / "input_params.csv")
    if path.exists():
        result = json.loads(path.read_text())
        if result.get("dataset_id") != identity:
            raise ValueError("Split manifest belongs to a different dataset")
    else:
        if "split" in frame:
            assignments = frame["split"].tolist()
            for field in ("sn_spectrum", "gal_spectrum", "family_id"):
                if field in frame and (frame.groupby(field)["split"].nunique() > 1).any():
                    raise ValueError(f"{field} leaks across dataset splits")
        else:
            # Connected components prevent either source or host templates crossing splits.
            parent = list(range(len(frame)))
            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            for field in ("sn_spectrum", "gal_spectrum", "family_id"):
                if field in frame:
                    for indices in frame.groupby(field).indices.values():
                        for i in indices[1:]:
                            parent[find(int(i))] = find(int(indices[0]))
            groups = sorted(set(find(i) for i in range(len(frame))))
            if len(groups) < 3:
                raise ValueError("Need at least three independent families for train/validation/holdout")
            rng = np.random.default_rng(seed)
            rng.shuffle(groups)
            n_val = max(1, min(int(len(groups) * val_ratio), (len(groups) - 1) // 2))
            mapping = {g: ("validation" if i < n_val else "holdout" if i < 2*n_val else "train")
                       for i, g in enumerate(groups)}
            assignments = [mapping[find(i)] for i in range(len(frame))]
        result = {"schema": SCHEMA, "dataset_id": identity, "seed": seed,
                  "assignments": assignments}
        if any(s not in SPLITS for s in assignments):
            raise ValueError("Unknown split label")
    assignments = result["assignments"]
    if any(s not in SPLITS for s in assignments) or not all(s in assignments for s in SPLITS):
        raise ValueError("Every experiment needs nonempty train, validation, and holdout sets")
    if result.get("schema") != SCHEMA or len(assignments) != len(frame):
        raise ValueError("Invalid split schema or row count")
    if "split" in frame and assignments != frame["split"].tolist():
        raise ValueError("Split manifest disagrees with sealed dataset labels")
    grouped = frame.assign(_partition=assignments)
    for field in ("sn_spectrum", "gal_spectrum", "family_id"):
        if field in grouped and (grouped.groupby(field)["_partition"].nunique() > 1).any():
            raise ValueError(f"{field} leaks across dataset splits")
    if not path.exists():
        path.write_text(json.dumps(result, indent=2) + "\n")
    result["split_id"] = _digest(result)
    return result


def dataset_splits(dataset, root: str | Path, *, seed: int = 42, val_ratio: float = 0.2):
    """Map immutable original-row membership through a dataset's filtered row indices."""
    manifest = split_manifest(root, seed=seed, val_ratio=val_ratio)
    indices = getattr(dataset, "valid_indices", range(len(dataset)))
    assignments = manifest["assignments"]
    subsets = tuple(Subset(dataset, [i for i, original in enumerate(indices)
                                     if assignments[original] == name]) for name in SPLITS)
    if not all(len(ds) for ds in subsets):
        raise ValueError("Filtering/max_samples removed a required split; use a larger sample")
    return subsets
