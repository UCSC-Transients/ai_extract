"""Smoke test for spatial bg profile diagnostic plot."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ai_extract.training.paths import artificial_data_root
from ai_extract.training.stage4_extraction import load_arm_fits_2d, project_bg_sample
from ai_extract.training.stage4_spectrum_plots import plot_bg_spatial_profile
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.training.truth_geometry import truth_geometry_from_row
from ai_extract.training.galaxy_aperture import load_bg_truth_2d, load_gal_ap_truth


def test_plot_bg_spatial_profile_runs(tmp_path: Path, synthetic_dataset):
    root = str(synthetic_dataset)
    lab = pd.read_csv(f"{root}/spectra/labels.csv")
    row = lab.iloc[0]
    bimg = load_arm_fits_2d(root, row, "blue", column_skysub=False)
    rimg = load_arm_fits_2d(root, row, "red", column_skysub=False)
    geom = truth_geometry_from_row(row, bimg.shape[1])
    b_list = project_bg_sample(1.0, [-18.0, -6.9, 6.4, 18.5])
    out = tmp_path / "spatial.png"
    plot_bg_spatial_profile(
        tag="obs0017",
        blue_img=bimg,
        red_img=rimg,
        trace_blue=geom.spine_blue(bimg.shape[1]),
        trace_red=geom.spine_red(rimg.shape[1]),
        tp_blue=TraceFinderParams(),
        tp_red=TraceFinderParams(),
        b_sample=b_list,
        width_px=1.0,
        out_path=str(out),
        legendre_blue=geom.legendre_blue,
        legendre_red=geom.legendre_red,
        blue_bg_truth_2d=load_bg_truth_2d(root, row["blue_bg_truth"]),
        red_bg_truth_2d=load_bg_truth_2d(root, row["red_bg_truth"]),
        blue_gal_ap=load_gal_ap_truth(root, row["blue_gal_ap_truth"]),
        red_gal_ap=load_gal_ap_truth(root, row["red_gal_ap_truth"]),
    )
    assert out.is_file()
    assert out.stat().st_size > 5000
