"""Generate easy/soft synthetic observations and tag legacy labels with bg_regime."""
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

from ai_extract.batch_generate_spectra import (
    REPO_ROOT,
    run_batch,
    double_truncated_gaussian,
    generate_trace_coefficients,
    select_random_file,
    truncated_gaussian,
)
from ai_extract.synthetic.generate import generate_observation_pair
from ai_extract.training.paths import artificial_data_root
from ai_extract.training.stage1_bounds import sn_pos_sample_bounds
from ai_extract.training.stage4_bg_regime import annotate_bg_regime_labels, ensure_bg_regime_labels
from ai_extract.training.stage4_tough_examples import annotate_labels_df, tough_indices_for_dataset


def _base_generation_params(rng: np.random.Generator) -> dict:
    fudge = 1.0
    sn_lo, sn_hi = sn_pos_sample_bounds()
    sn_pos = double_truncated_gaussian(80.0, 10.0, sn_lo, sn_hi, rng)
    return {
        "sn_pos": sn_pos,
        "gal_pos": float(sn_pos),
        "sn_scale": double_truncated_gaussian(5000 / fudge, 3000 / fudge, 1e-4, 25000 / fudge, rng),
        "seeing": truncated_gaussian(2.2, 0.3, 1.5, rng),
        "gal_width": truncated_gaussian(15.0, 5.0, 1.5, rng),
        "sn_gal_ratio": 1.0,
        "sky_ratio": 10 ** float(rng.normal(0, 1.5)),
        "snr": 10 ** double_truncated_gaussian(0.6, 0.6, -6, 2, rng),
        "y_size": 160,
        "x_size": 1200,
        "blue_sens": os.path.join(REPO_ROOT, "blue_sens.txt"),
        "red_sens": os.path.join(REPO_ROOT, "red_sens.txt"),
        "blue_wstart": 3500.0,
        "blue_wend": 5550.0,
        "red_wstart": 5500.0,
        "red_wend": 9400.0,
    }


def params_for_easy(rng: np.random.Generator) -> dict:
    p = _base_generation_params(rng)
    p.update(
        {
            "include_galaxy": False,
            "sky_mode": "column",
            "sky_tilt_span_px": 0.0,
            "scenario": "easy_sky_only",
            "bg_regime": "easy",
        }
    )
    return p


def params_for_soft(rng: np.random.Generator) -> dict:
    p = _base_generation_params(rng)
    sn_pos = float(p["sn_pos"])
    sign = float(rng.choice([-1.0, 1.0]))
    gal_pos = float(np.clip(sn_pos + sign * rng.uniform(15.0, 45.0), 5.0, 155.0))
    if abs(gal_pos - sn_pos) < 15.0:
        gal_pos = float(np.clip(sn_pos + sign * 15.0, 5.0, 155.0))
    p.update(
        {
            "gal_pos": gal_pos,
            "sn_gal_ratio": float(rng.uniform(1.05, 2.5)),
            "include_galaxy": True,
            "sky_mode": "tilt",
            "sky_tilt_span_px": float(rng.uniform(0.0, 2.0)),
            "scenario": "soft_host_far",
            "bg_regime": "soft",
        }
    )
    return p


def run_regime_batch(
    *,
    n_easy: int,
    n_soft: int,
    output_dir: str,
    sn_dir: str = "sn_input",
    gal_dir: str = "gal_input",
    seed: int | None = None,
    start_index: int = 1304,
) -> pd.DataFrame:
    return run_batch(n_easy+n_soft, output_dir, sn_dir, gal_dir, seed,
                     start_index=start_index, regimes=["easy"]*n_easy+["soft"]*n_soft)


def tag_legacy_bg_regimes(output_dir: str) -> pd.DataFrame:
    raise ValueError("Labels are immutable; use in-memory regime annotation or a newly generated dataset")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate easy/soft regime data and tag bg_regime")
    p.add_argument("--output-dir", default="")
    p.add_argument("--easy", type=int, default=50)
    p.add_argument("--soft", type=int, default=50)
    p.add_argument("--start-index", type=int, default=1304)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag-only", action="store_true", help="only tag default/tough on existing labels")
    args = p.parse_args()
    out = args.output_dir or str(artificial_data_root())
    if not args.tag_only:
        run_regime_batch(
            n_easy=args.easy,
            n_soft=args.soft,
            output_dir=out,
            seed=args.seed,
            start_index=args.start_index,
        )
    if args.tag_only:
        tag_legacy_bg_regimes(out)
    print(f"done output_dir={out} easy={args.easy} soft={args.soft} tag_only={args.tag_only}", flush=True)


if __name__ == "__main__":
    main()
