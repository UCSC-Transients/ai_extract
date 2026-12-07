"""Strict checkpoint envelopes with architecture, input, and experiment provenance."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

from ai_extract.measurement import INSTRUMENT, MEASUREMENT_VERSION, PREPROCESSING_VERSION
from ai_extract.training.provenance import dataset_identity, split_manifest


def save_checkpoint(model, path, *, root=None, config=None, mode="synthetic-supervised") -> None:
    """Save all weights plus the exact contracts; no implicit legacy migration."""
    payload = {
        "schema": 1, "architecture": type(model).__name__,
        "preprocessing": PREPROCESSING_VERSION, "measurement": MEASUREMENT_VERSION,
        "instrument": INSTRUMENT, "mode": mode,
        "config": asdict(config) if is_dataclass(config) else (config or {}),
        "state_dict": model.state_dict(),
        "dataset_id": dataset_identity(root) if root else "unit-test",
        "split_id": split_manifest(root)["split_id"] if root else "unit-test",
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def read_checkpoint(path, device="cpu") -> dict:
    """Reject missing, bare, incompatible, or unversioned weights before touching a model."""
    payload = torch.load(path, map_location=device, weights_only=True)
    expected = {"schema": 1, "preprocessing": PREPROCESSING_VERSION,
                "measurement": MEASUREMENT_VERSION, "instrument": INSTRUMENT}
    if not isinstance(payload, dict) or any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unsupported checkpoint contract: {path}; retrain with current code")
    if not isinstance(payload.get("state_dict"), dict):
        raise ValueError("Checkpoint has no state dictionary")
    return payload


def load_checkpoint(model, path, device="cpu", *, root=None, deployment=False):
    """Strict restore; optionally require matching experiment or reject oracle training."""
    payload = read_checkpoint(path, device)
    if payload["architecture"] != type(model).__name__:
        raise ValueError(f"Checkpoint architecture {payload['architecture']} != {type(model).__name__}")
    if root and (payload["dataset_id"] != dataset_identity(root)
                 or payload["split_id"] != split_manifest(root)["split_id"]):
        raise ValueError("Checkpoint dataset/split does not match this experiment")
    if deployment and payload["mode"].startswith("oracle"):
        raise ValueError("Oracle geometry/context checkpoint cannot be deployed")
    # Validate before load_state_dict, which may copy some weights before raising.
    state = payload["state_dict"]
    target = model.state_dict()
    if state.keys() != target.keys() or any(state[k].shape != target[k].shape for k in state):
        raise ValueError("Checkpoint tensor keys/shapes do not match model")
    model.load_state_dict(state, strict=True)
    return payload
