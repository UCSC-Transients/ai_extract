"""Sky row cross-correlation lag for skyline tilt."""
from __future__ import annotations

import numpy as np

from ai_extract.synthetic.generate import build_column_sky_image, build_sky_image_2d
from ai_extract.training.sky_row_correlation import (
    estimate_xcorr_lag_px,
    skyline_row_lag_px,
    skyline_tilt_features_for_image,
)


def test_xcorr_lag_detects_shift():
    x = np.linspace(0, 4 * np.pi, 400)
    ref = np.sin(x) + 0.1 * np.random.default_rng(0).normal(size=x.size)
    sig = np.roll(ref, 3)
    lag = estimate_xcorr_lag_px(ref, sig, max_lag=8)
    assert abs(lag - 3.0) <= 1.0


def test_column_sky_has_near_zero_tilt():
    spec = np.linspace(1.0, 2.0, 200)
    img = build_column_sky_image(spec, ny=80, nx=200)
    lag_px, lag_norm = skyline_tilt_features_for_image(img)
    assert abs(lag_px) < 0.5
    assert abs(lag_norm) < 0.1


def test_tilted_sky_has_nonzero_row_lag():
    x = np.linspace(0, 4 * np.pi, 200)
    spec = 100.0 + 10.0 * np.sin(x)
    img = build_sky_image_2d(spec, ny=80, nx=200, sky_mode="tilt", tilt_span_px=2.0)
    lag = skyline_row_lag_px(img, row_lo=5, row_hi=74)
    assert abs(lag) >= 1.0


def test_xcorr_max_lag_from_synthetic_tilt_math():
    from ai_extract.synthetic.generate import (
        SKY_TILT_SPAN_PX_MAX,
        sky_row_lag_extent_px,
        sky_xcorr_max_lag_px,
    )

    ny = 160
    extent = sky_row_lag_extent_px(SKY_TILT_SPAN_PX_MAX, ny, edge_margin=5)
    assert abs(extent - SKY_TILT_SPAN_PX_MAX * 149.0 / 159.0) < 1e-6
    max_lag = sky_xcorr_max_lag_px(ny, edge_margin=5)
    assert max_lag == int(np.ceil(extent * 1.25))


def test_xcorr_search_bounded_away_from_spurious_peak():
    x = np.linspace(0, 20 * np.pi, 400)
    ref = np.sin(x)
    sig = np.roll(ref, 50)
    lag_tight = estimate_xcorr_lag_px(ref, sig, max_lag=3)
    assert abs(lag_tight) <= 3
    lag_wide = estimate_xcorr_lag_px(ref, sig, max_lag=60)
    assert abs(lag_wide - 50.0) <= 2.0
