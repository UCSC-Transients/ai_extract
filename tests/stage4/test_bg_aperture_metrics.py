"""Galaxy-aperture MSE after sky subtract (not full bg vs gal+sky)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_extract.training.bg_aperture_metrics import bg_ap_metrics_pair
from ai_extract.training.paths import artificial_data_root
from ai_extract.training.stage4_extraction import load_arm_fits_2d, project_bg_sample
from ai_extract.training.truth_geometry import truth_geometry_from_row


def test_gal_ap_mse_uses_sky_subtracted_galaxy_residual(synthetic_dataset):
    root = str(synthetic_dataset)
    lab = pd.read_csv(f"{root}/spectra/labels.csv")
    row = lab.iloc[0]
    bimg = load_arm_fits_2d(root, row, "blue", column_skysub=False)
    rimg = load_arm_fits_2d(root, row, "red", column_skysub=False)
    geom = truth_geometry_from_row(row, bimg.shape[1])
    b_list = project_bg_sample(1.0, [-15.8, -4.87, 5.14, 15.99])
    metrics = bg_ap_metrics_pair(
        blue_img=bimg,
        red_img=rimg,
        trace_blue=geom.spine_blue(bimg.shape[1]),
        trace_red=geom.spine_red(rimg.shape[1]),
        center_blue=geom.center_blue,
        center_red=geom.center_red,
        tp_blue=geom.tp_blue,
        tp_red=geom.tp_red,
        b_sample=b_list,
        width_px=1.0,
        data_root=root,
        row=row,
        legendre_blue=geom.legendre_blue,
        legendre_red=geom.legendre_red,
    )
    gal_mse = float(metrics["gal_ap_mse"])
    full_mse = float(metrics["bg_full_mse"])
    assert np.isfinite(gal_mse)
    # With consistent truths, ext_gal - gal_truth == ext_bg - bg_truth_ap (sky cancels).
    assert gal_mse == pytest.approx(full_mse, rel=1e-9)
