"""Batch synthetic dataset generation (in-process, 4-digit obs IDs)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from ai_extract.training.provenance import seal_dataset, split_manifest

import numpy as np
import pandas as pd

from ai_extract.synthetic.generate import generate_observation_pair
from ai_extract.training.stage1_bounds import sn_pos_sample_bounds

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def truncated_gaussian(mean, std, min_val, rng=None):
    rng = rng or np.random.default_rng()
    value = rng.normal(mean, std)
    while value < min_val:
        value = rng.normal(mean, std)
    return value


def double_truncated_gaussian(mean, std, min_val, max_val, rng=None):
    rng = rng or np.random.default_rng()
    value = rng.normal(mean, std)
    while value < min_val or value > max_val:
        value = rng.normal(mean, std)
    return value


def select_random_file(directory, rng=None):
    rng = rng or np.random.default_rng()
    d = directory if os.path.isabs(directory) else os.path.join(REPO_ROOT, directory)
    return str(rng.choice(sorted(str(p) for p in Path(d).iterdir() if p.is_file())))


def generate_trace_coefficients(rng: np.random.Generator):
    return {
        "trace_a": 0.0,
        "trace_b": float(rng.uniform(-2.5, 2.5)),
        "trace_c": float(rng.uniform(-2.5, 2.5)),
        "trace_d": float(rng.uniform(-2.0, 2.0)),
    }


def run_batch(
    n: int,
    output_dir: str,
    sn_dir: str = "sn_input",
    gal_dir: str = "gal_input",
    seed: int | None = None,
    *,
    start_index: int = 1,
    append: bool = False,
    regimes: list[str] | None = None,
) -> pd.DataFrame:
    if append:
        raise ValueError("Appending mutates dataset identity; generate a new dataset")
    if seed is None:
        raise ValueError("A seed is required for reproducible generation")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Output must be empty; existing datasets are immutable")
    rng = np.random.default_rng(seed)
    template_pools = []
    for directory in (sn_dir, gal_dir):
        d = Path(directory) if Path(directory).is_absolute() else Path(REPO_ROOT) / directory
        files = sorted(str(p) for p in d.iterdir() if p.is_file())
        if len(files) < 3:
            raise ValueError("Need three independent templates per source class")
        template_pools.append({"validation": files[:1], "holdout": files[1:2], "train": files[2:]})
    os.makedirs(os.path.join(output_dir, "spectra"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "truth_spectra"), exist_ok=True)

    sky_path = os.path.join(REPO_ROOT, "licksky.txt")
    blue_sens = os.path.join(REPO_ROOT, "blue_sens.txt")
    red_sens = os.path.join(REPO_ROOT, "red_sens.txt")

    rows = []
    for i in range(n):
        obs_index = start_index + i
        split = ("train", "validation", "holdout", "train", "train")[i % 5]
        sn_file = str(rng.choice(template_pools[0][split]))
        gal_file = str(rng.choice(template_pools[1][split]))
        sn_lo, sn_hi = sn_pos_sample_bounds()
        sn_pos = double_truncated_gaussian(80.0, 10.0, sn_lo, sn_hi, rng)
        gal_pos = float(np.clip(rng.normal(80.0, 25.0), 5.0, 155.0))
        fudge = 1.0
        params = {
            "sn_pos": sn_pos,
            "gal_pos": gal_pos,
            "sn_scale": double_truncated_gaussian(5000 / fudge, 3000 / fudge, 1e-4, 25000 / fudge, rng),
            "seeing": truncated_gaussian(2.2, 0.3, 1.5, rng),
            "gal_width": truncated_gaussian(15.0, 5.0, 1.5, rng),
            "sn_gal_ratio": 10 ** double_truncated_gaussian(-0.8, 0.5, -6, 2, rng),
            "sky_ratio": 10 ** float(rng.normal(0, 1.5)),
            "snr": 10 ** double_truncated_gaussian(0.6, 0.6, -6, 2, rng),
            "y_size": 160,
            "x_size": 1200,
            "blue_sens": blue_sens,
            "red_sens": red_sens,
            "blue_wstart": 3500.0,
            "blue_wend": 5550.0,
            "red_wstart": 5500.0,
            "red_wend": 9400.0,
        }
        if regimes:
            from ai_extract.synthetic.regime_batch import params_for_easy, params_for_soft
            params.update((params_for_easy if regimes[i] == "easy" else params_for_soft)(rng))
        trace_blue = generate_trace_coefficients(rng)
        trace_red = generate_trace_coefficients(rng)
        pair = generate_observation_pair(
            index=obs_index,
            sn_path=sn_file,
            gal_path=gal_file,
            sky_path=sky_path,
            output_dir=output_dir,
            params=params,
            trace_blue=trace_blue,
            trace_red=trace_red,
            rng=rng,
        )
        pair.row["split"] = split
        rows.append(pair.row)

    labels_df = pd.DataFrame(rows)
    labels_path = os.path.join(output_dir, "spectra", "labels.csv")
    params_path = os.path.join(output_dir, "input_params.csv")
    if append and os.path.isfile(labels_path):
        prev = pd.read_csv(labels_path)
        labels_df = pd.concat([prev, labels_df], ignore_index=True)
    labels_df.to_csv(labels_path, index=False)

    params_df = labels_df[
        ["blue_image", "red_image", "center_y", "seeing_arcsec"]
    ].copy()
    params_df.to_csv(params_path, index=False)
    seal_dataset(output_dir, seed=seed, templates=[sky_path, blue_sens, red_sens] +
                 [f for pool in template_pools for files in pool.values() for f in files])
    if n >= 3:
        split_manifest(output_dir, seed=seed)
    return labels_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--sn-dir", default="sn_input")
    parser.add_argument("--gal-dir", default="gal_input")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="First observation index (4-digit obs ID)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append rows to existing spectra/labels.csv instead of overwriting",
    )
    args = parser.parse_args()
    run_batch(
        n=args.n,
        output_dir=args.output_dir,
        sn_dir=args.sn_dir,
        gal_dir=args.gal_dir,
        seed=args.seed,
        start_index=args.start_index,
        append=args.append,
    )


if __name__ == "__main__":
    main()
