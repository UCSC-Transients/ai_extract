"""Unit tests for Stage 5 SN spectrum aperture loss."""
from __future__ import annotations

import math

import numpy as np

from ai_extract.training.sn_spectrum_aperture_loss import (
    sn_spectrum_arm_metrics,
    sn_spectrum_continuum_mask,
    sn_spectrum_flux_loss,
    sn_spectrum_shape_loss,
)


def test_shape_loss_zero_for_identical_spectra():
    n = 400
    truth = np.linspace(50.0, 150.0, n) + 10.0 * np.sin(np.linspace(0, 8, n))
    mask = np.ones(n, dtype=bool)
    l_shape = sn_spectrum_shape_loss(truth, truth, mask)
    assert l_shape < 0.05


def test_shape_loss_increases_with_offset():
    n = 400
    truth = np.linspace(50.0, 150.0, n)
    ext = truth + 5.0
    mask = np.ones(n, dtype=bool)
    l0 = sn_spectrum_shape_loss(truth, truth, mask)
    l1 = sn_spectrum_shape_loss(ext, truth, mask)
    assert l1 > l0


def test_flux_loss_ideal_at_unit_ratio():
    n = 200
    truth = np.linspace(80.0, 120.0, n)
    ext = 2.0 * truth
    mask = np.ones(n, dtype=bool)
    l_flux, ratio, skipped = sn_spectrum_flux_loss(ext, truth, mask)
    assert not skipped
    assert ratio == 2.0
    assert abs(l_flux - 1.0) < 1e-9


def test_flux_loss_zero_when_medians_match():
    n = 200
    truth = np.linspace(80.0, 120.0, n)
    ext = truth.copy()
    mask = np.ones(n, dtype=bool)
    l_flux, ratio, skipped = sn_spectrum_flux_loss(ext, truth, mask)
    assert not skipped
    assert abs(ratio - 1.0) < 1e-9
    assert l_flux < 1e-12


def test_negative_flux_remains_a_penalized_measurement():
    n = 200
    truth = np.linspace(80.0, 120.0, n)
    ext = -0.5 * np.ones(n)
    mask = np.ones(n, dtype=bool)
    l_flux, ratio, skipped = sn_spectrum_flux_loss(ext, truth, mask)
    assert not skipped
    assert l_flux > 1.0
    assert ratio < 0


def test_full_range_metric_includes_sky_lines():
    n = 100
    peaks = (40, 70)
    mask = sn_spectrum_continuum_mask(n=n, sn_truth=np.ones(n), sky_line_peaks=peaks)
    assert mask[40]
    assert mask[70]
    assert mask[50]


def test_arm_metrics_combined():
    n = 300
    t = np.linspace(60.0, 140.0, n)
    m = sn_spectrum_arm_metrics(t, t, shape_weight=1.0, flux_weight=0.25)
    assert m["L_shape"] < 0.1
    assert abs(m["flux_ratio"] - 1.0) < 1e-6
    assert math.isfinite(m["L_total"])


def test_robust_shape_reduces_outlier_impact():
    n = 400
    truth = np.linspace(50.0, 150.0, n)
    ext = truth.copy()
    ext[120] += 200.0
    mask = np.ones(n, dtype=bool)
    l_plain = sn_spectrum_shape_loss(ext, truth, mask, robust_shape=False)
    l_robust = sn_spectrum_shape_loss(ext, truth, mask, robust_shape=True, huber_delta_sigma=2.0)
    assert l_robust < l_plain
