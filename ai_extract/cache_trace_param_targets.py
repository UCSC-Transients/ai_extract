"""Build per-observation blue/red ``t_*`` targets (coordinate search vs simulator truth)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from ai_extract.training.per_sample_trace_search import (
    obs_key_from_row,
    save_trace_param_cache,
    search_spectrum_pair,
)
from ai_extract.training.stage1_trainer import CenterSupervisedDataset
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.paths import artificial_data_root, ensure_layout, trace_param_cache_path


def build_cache(
    root: Path,
    *,
    max_samples: int = 0,
    random_trials: int = 12,
    coordinate_passes: int = 3,
    output: Path | None = None,
) -> Path:
    ensure_layout()
    root = root.resolve()
    ds = CenterSupervisedDataset(
        str(root / "input_params.csv"),
        str(root),
        labels_csv=str(root / "spectra" / "labels.csv"),
    )
    indices = ds.valid_indices
    if max_samples > 0:
        indices = indices[:max_samples]
    cache: dict = {}
    for n, base_idx in enumerate(indices):
        row = ds.labels.iloc[base_idx]
        key = obs_key_from_row(row)
        blue, red = ds.base[base_idx]
        bimg = arm_science_channel(blue.numpy() if hasattr(blue, "numpy") else blue, "blue")
        rimg = arm_science_channel(red.numpy() if hasattr(red, "numpy") else red, "red")
        cy = float(row["center_y"])
        import numpy as np

        tb = np.array([float(row[c]) for c in ("trace_b_b", "trace_b_c", "trace_b_d")])
        tr = np.array([float(row[c]) for c in ("trace_r_b", "trace_r_c", "trace_r_d")])
        cache[key] = search_spectrum_pair(
            bimg,
            rimg,
            cy,
            tb,
            tr,
            seed=base_idx,
            random_trials=random_trials,
            coordinate_passes=coordinate_passes,
        )
        if (n + 1) % 20 == 0:
            print(f"cached {n + 1}/{len(indices)}", flush=True)
    out = output or trace_param_cache_path()
    from ai_extract.training.provenance import dataset_identity
    cache["__metadata__"] = {"schema": 1, "dataset_id": dataset_identity(root, verify=True),
                             "random_trials": random_trials, "coordinate_passes": coordinate_passes}
    save_trace_param_cache(cache, out)
    print(f"wrote {len(cache)-1} targets plus provenance -> {out}", flush=True)
    return out


def main() -> None:
    import numpy as np  # noqa: F401 — used via search_spectrum_pair callers

    p = argparse.ArgumentParser(description="Cache per-sample blue/red t_* vs simulator truth")
    p.add_argument("--root", default="", help="artificial data root (default: artificial_data/)")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--random-trials", type=int, default=12)
    p.add_argument("--coordinate-passes", type=int, default=3)
    p.add_argument("--output", default="")
    args = p.parse_args()
    root = Path(args.root) if args.root else artificial_data_root()
    out = Path(args.output) if args.output else None
    build_cache(
        root,
        max_samples=args.max_samples,
        random_trials=args.random_trials,
        coordinate_passes=args.coordinate_passes,
        output=out,
    )


if __name__ == "__main__":
    main()
