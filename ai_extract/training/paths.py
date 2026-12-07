"""Artifact locations outside the installed package; override with AIEXTRACT_WORKSPACE."""
from __future__ import annotations
import os
from pathlib import Path

TRAINING_PKG_DIR = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("AIEXTRACT_WORKSPACE", str(Path.home() / ".cache" / "aiextract"))).expanduser()
ARTIFICIAL_DATA = Path(os.environ.get("AIEXTRACT_DATA_ROOT", str(WORKSPACE / "artificial_data"))).expanduser()
STAGE1_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR, STAGE5_DIR = (WORKSPACE / f"stage{i}" for i in range(1, 6))
STAGE1_TRAINING, STAGE2_TRAINING = STAGE1_DIR, STAGE2_DIR

def artificial_data_root() -> Path:
    return ARTIFICIAL_DATA

def ensure_layout() -> None:
    for stage in range(1, 6):
        for kind in ("runs", "checkpoints", "cache"):
            (WORKSPACE / f"stage{stage}" / kind).mkdir(parents=True, exist_ok=True)

def stage_runs_dir(stage: int) -> Path:
    path = WORKSPACE / f"stage{stage}" / "runs"
    path.mkdir(parents=True, exist_ok=True)
    return path

def stage_run_dir(stage: int, timestamp: str) -> Path:
    return stage_runs_dir(stage) / timestamp

def stage_cache_dir(stage: int) -> Path:
    path = WORKSPACE / f"stage{stage}" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path

def stage_checkpoint(stage: int, name: str) -> Path:
    path = WORKSPACE / f"stage{stage}" / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def resolve_checkpoint(stage: int, name: str) -> Path:
    if not name:
        raise ValueError("Checkpoint path must be explicit")
    path = Path(name).expanduser()
    return path if path.is_absolute() or len(path.parts) > 1 else stage_checkpoint(stage, name)

def resolve_run_subdir(stage: int, name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else stage_runs_dir(stage) / name

def trace_finder_params_path() -> Path:
    return stage_cache_dir(2) / "trace_finder_params.json"

def trace_param_cache_path() -> Path:
    return stage_cache_dir(2) / "per_sample_trace_params.json"
