"""Unit tests for Stage 4 center-column background loss."""
from __future__ import annotations

import numpy as np
import pytest

from ai_extract.training.galaxy_aperture import convolved_gal_sigma_eff
from ai_extract.training.stage4_bg_center_column_loss import (
    DEFAULT_HALF_WIDTH_PX,
    bg_center_column_loss,
    bg_center_column_loss_detail,
    pick_spread_column_indices,
    pick_worst_column_indices,
    trace_window_ratio_integral,
)
from ai_extract.training.stage4_extraction import (
    STAGE4_BG_GROW,
    STAGE4_BG_HIGH_REJECT,
    STAGE4_BG_LOW_REJECT,
    STAGE4_BG_NAVERAGE,
    STAGE4_BG_NITERATE,
    STAGE4_BG_ORDER,
)
from ai_extract.training.synthetic_bg_truth import ForwardBgTruth1d, analytic_bg_truth_at_offset


def _apall_params(*, width_px: float = 2.0, b_sample: list[float] | None = None) -> dict:
    if b_sample is None:
        b_sample = [-18.0, -8.0, 8.0, 18.0]
    return {
        "width": float(width_px),
        "b_sample": [float(v) for v in b_sample],
        "b_order": int(STAGE4_BG_ORDER),
        "b_naverage": int(STAGE4_BG_NAVERAGE),
        "b_niterate": int(STAGE4_BG_NITERATE),
        "b_low_reject": float(STAGE4_BG_LOW_REJECT),
        "b_high_reject": float(STAGE4_BG_HIGH_REJECT),
        "b_grow": float(STAGE4_BG_GROW),
    }


def _flat_forward(
    nx: int,
    *,
    sky_level: float = 100.0,
    gal_amplitude: float = 0.0,
    gal_trace: float = 42.0,
    sn_trace: float = 40.0,
    gal_fwhm_pix: float = 10.0,
    seeing_fwhm_pix: float = 2.0,
) -> ForwardBgTruth1d:
    return ForwardBgTruth1d(
        sky_counts=np.full(nx, float(sky_level), dtype=np.float64),
        gal_amplitude=np.full(nx, float(gal_amplitude), dtype=np.float64),
        gal_trace=np.full(nx, float(gal_trace), dtype=np.float64),
        gal_fwhm_pix=float(gal_fwhm_pix),
        seeing_fwhm_pix=float(seeing_fwhm_pix),
        sky_mode="column",
        sky_tilt_span_px=0.0,
    )


def test_convolved_sigma_quadrature_sum():
    gal_fwhm = 10.0
    seeing = 2.0
    sigma_eff = convolved_gal_sigma_eff(gal_fwhm, seeing)
    sigma_gal = gal_fwhm / 2.355
    sigma_psf = seeing / 2.355
    assert sigma_eff == pytest.approx(float(np.sqrt(sigma_gal**2 + sigma_psf**2)))


def test_perfect_match_integral_is_zero():
    forward = _flat_forward(1, sky_level=100.0, gal_amplitude=0.0)
    integral = trace_window_ratio_integral(
        100.0,
        0.0,
        forward=forward,
        x_col=0,
        sn_trace_y=40.0,
        ny=80,
        nx=1,
    )
    assert np.isfinite(integral)
    assert integral == pytest.approx(0.0, abs=1e-10)


def test_constant_offset_yields_positive_integral():
    forward = _flat_forward(1, sky_level=100.0, gal_amplitude=0.0)
    integral = trace_window_ratio_integral(
        110.0,
        0.0,
        forward=forward,
        x_col=0,
        sn_trace_y=40.0,
        ny=80,
        nx=1,
    )
    expected = (1.0 / 11.0) * (2.0 * DEFAULT_HALF_WIDTH_PX)
    assert integral > 0.0
    assert integral == pytest.approx(expected, rel=1e-6)


def test_integral_uses_absolute_value():
    forward_high = _flat_forward(1, sky_level=110.0, gal_amplitude=0.0)
    forward_low = _flat_forward(1, sky_level=90.0, gal_amplitude=0.0)
    high = trace_window_ratio_integral(
        100.0,
        0.0,
        forward=forward_high,
        x_col=0,
        sn_trace_y=40.0,
        ny=80,
        nx=1,
    )
    low = trace_window_ratio_integral(
        100.0,
        0.0,
        forward=forward_low,
        x_col=0,
        sn_trace_y=40.0,
        ny=80,
        nx=1,
    )
    assert high == pytest.approx(low, rel=1e-6)


def test_analytic_truth_is_sky_plus_convolved_gaussian():
    ny = 80
    nx = 1
    sn_trace = 40.0
    gal_trace = 42.0
    gal_fwhm = 10.0
    seeing = 2.0
    forward = _flat_forward(
        nx,
        sky_level=50.0,
        gal_amplitude=10.0,
        gal_trace=gal_trace,
        gal_fwhm_pix=gal_fwhm,
        seeing_fwhm_pix=seeing,
    )
    at_trace = float(
        analytic_bg_truth_at_offset(
            0.0,
            forward=forward,
            x_col=0,
            sn_trace_y=sn_trace,
            ny=ny,
            nx=nx,
        )
    )
    far = float(
        analytic_bg_truth_at_offset(
            20.0,
            forward=forward,
            x_col=0,
            sn_trace_y=sn_trace,
            ny=ny,
            nx=nx,
        )
    )
    assert at_trace > far
    assert far == pytest.approx(50.0, rel=1e-6)


def test_arm_loss_mean_over_columns():
    ny, nx = 80, 12
    trace = np.full(nx, 40.0)
    params = _apall_params()
    truth = np.full((ny, nx), 100.0)
    image = truth.copy()
    fit = truth.copy()
    sky_ap = np.full(nx, 100.0)
    gal_ap = np.zeros(nx)
    forward = _flat_forward(nx, sky_level=100.0, gal_amplitude=0.0, gal_trace=42.0)
    loss = bg_center_column_loss(
        fit,
        truth,
        trace,
        image,
        params,
        forward,
        sky_ap=sky_ap,
        gal_truth_ap=gal_ap,
    )
    detail = bg_center_column_loss_detail(
        fit,
        truth,
        trace,
        image,
        params,
        forward,
        sky_ap=sky_ap,
        gal_truth_ap=gal_ap,
    )
    assert np.isfinite(loss)
    assert loss == detail.arm_loss
    assert loss == pytest.approx(0.0, abs=1e-10)


def test_pick_spread_and_worst_helpers():
    cols = pick_spread_column_indices(100, n_pick=5)
    assert len(cols) == 5
    ny, nx = 80, 8
    trace = np.full(nx, 40.0)
    params = _apall_params()
    truth = np.full((ny, nx), 100.0)
    image = truth.copy()
    image[:, 3] = 120.0
    fit = image.copy()
    sky_ap = np.full(nx, 100.0)
    gal_ap = np.zeros(nx)
    forward = _flat_forward(nx, sky_level=100.0, gal_amplitude=0.0, gal_trace=42.0)
    detail = bg_center_column_loss_detail(
        fit,
        truth,
        trace,
        image,
        params,
        forward,
        sky_ap=sky_ap,
        gal_truth_ap=gal_ap,
    )
    worst = pick_worst_column_indices(detail, n_pick=2)
    assert 3 in worst
