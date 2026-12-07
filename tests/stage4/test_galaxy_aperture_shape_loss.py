"""Galaxy-at-aperture block-residual loss: noise scale, bias, SN structure."""
from __future__ import annotations

import numpy as np

from ai_extract.training.galaxy_aperture_shape_loss import (
    DEFAULT_BLOCK_BIAS_PX,
    _noise_block_scale,
    continuum_mask,
    gal_ap_block_residual_loss,
    gal_ap_cosine_shape_diagnostic,
    gal_ap_shape_metrics,
    gal_ap_sn_leak_score,
    gal_ap_spurious_rms,
)
from ai_extract.training.stage4_bg_loss import Stage4LossWeights, weighted_stage4_total


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(d * d))


def _galaxy_truth(n: int, amp: float = 100.0) -> np.ndarray:
    return amp + amp * 0.3 * np.sin(np.linspace(0.0, 5.0, n))


def test_noise_only_block_loss_invariant_to_sigma():
    """Pure noise should score ~0.67 regardless of amplitude (noise-based scale)."""
    for sigma in (15.0, 120.0, 800.0):
        rng = np.random.default_rng(int(sigma))
        n = 600
        pred = rng.normal(0.0, sigma, size=n)
        block, _, _, combined, _ = gal_ap_shape_metrics(
            pred, np.zeros(n), block_px=DEFAULT_BLOCK_BIAS_PX
        )
        assert np.isfinite(combined)
        assert 0.35 < combined < 1.45, f"sigma={sigma} combined={combined}"


def test_zero_mean_noise_low_block_high_mse():
    rng = np.random.default_rng(42)
    n = 600
    truth = _galaxy_truth(n, amp=120.0)
    pred = truth + rng.normal(0.0, 40.0, size=n)
    block, _, _, combined, _ = gal_ap_shape_metrics(pred, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    mse = _mse(pred, truth)
    assert mse > 1000.0
    assert combined < 1.5


def test_constant_offset_high_block():
    n = 600
    truth = _galaxy_truth(n, amp=150.0)
    pred = truth + 80.0 + np.random.default_rng(0).normal(0.0, 8.0, size=n)
    block, bias, _, combined, _ = gal_ap_shape_metrics(pred, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    assert abs(bias - 80.0) < 5.0
    assert block > 3.0
    assert combined > 3.0


def test_dc_cancelled_slope_high_block():
    rng = np.random.default_rng(7)
    n = 600
    truth = _galaxy_truth(n, amp=200.0)
    x = np.linspace(-1.0, 1.0, n)
    pred = truth + 80.0 * x + rng.normal(0.0, 8.0, size=n)
    block, _, _, combined, _ = gal_ap_shape_metrics(pred, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    assert block > 2.0
    assert combined > 2.0


def test_sn_structure_in_residual_high_block_without_sn_leak_term():
    """SN absorbed into bg when gal≈0: L_block alone should fire."""
    n = 600
    truth = np.zeros(n)
    sn = np.zeros(n)
    sn[200:400] = 50.0 * np.sin(np.linspace(0.0, np.pi, 200)) ** 2
    ext_gal = 0.85 * sn
    block, _, sn_leak, combined, _ = gal_ap_shape_metrics(ext_gal, truth, sn_truth=sn)
    assert sn_leak > 0.5
    assert combined == block
    assert combined > 2.0


def test_bias_case_ranks_above_noise_only():
    rng = np.random.default_rng(99)
    n = 600
    truth = _galaxy_truth(n, amp=130.0)
    sigma = 35.0
    noise_only = truth + rng.normal(0.0, sigma, size=n)
    biased = truth + 70.0 + rng.normal(0.0, sigma, size=n)
    _, _, _, loss_noise, _ = gal_ap_shape_metrics(noise_only, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    _, _, _, loss_bias, _ = gal_ap_shape_metrics(biased, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    assert loss_bias > loss_noise


def test_strong_galaxy_offset_bias_not_suppressed_by_galaxy_amp():
    """Regression: old galaxy-amplitude scale made real bias look tiny."""
    n = 600
    truth = _galaxy_truth(n, amp=3000.0)
    pred = truth - 25.0
    block, _, _, combined, _ = gal_ap_shape_metrics(pred, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    assert combined > 2.0


def test_sky_line_spike_masked_from_block_loss():
    n = 600
    truth = _galaxy_truth(n, amp=80.0)
    pred = truth.copy()
    peak = 300
    pred[peak - 1 : peak + 2] += 800.0
    block_masked, _, _, combined_masked, _ = gal_ap_shape_metrics(
        pred, truth, sky_line_peaks=(peak,), block_px=DEFAULT_BLOCK_BIAS_PX
    )
    block_unmasked, _, _, combined_unmasked, _ = gal_ap_shape_metrics(
        pred, truth, block_px=DEFAULT_BLOCK_BIAS_PX
    )
    assert block_masked <= block_unmasked
    assert combined_masked <= combined_unmasked


def test_continuum_mask_excludes_sky_dominated_columns():
    n = 50
    gal = np.full(n, 10.0)
    sky = np.full(n, 5.0)
    sky[20] = 200.0
    mask = continuum_mask(n=n, sky_ap=sky, gal_truth=gal, sky_line_peaks=())
    assert not mask[20]
    assert mask.sum() == n - 1


def test_noise_block_scale_uses_pixel_mad():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 50.0, size=400)
    scale = _noise_block_scale(r, DEFAULT_BLOCK_BIAS_PX)
    expected = max(50.0 / np.sqrt(DEFAULT_BLOCK_BIAS_PX), 1.0 / np.sqrt(DEFAULT_BLOCK_BIAS_PX))
    assert abs(scale - expected) < 8.0


def test_spurious_alias_matches_sn_leak():
    n = 400
    truth = np.zeros(n)
    sn = np.sin(np.linspace(0.0, 4.0, n)) * 40.0
    ext = 0.9 * sn
    assert gal_ap_spurious_rms(ext, truth, sn_truth=sn) == gal_ap_sn_leak_score(ext, truth, sn)


def test_weighted_stage4_uses_gal_loss():
    w = Stage4LossWeights(gal_ap=1.0, sky_line_ratio=0.05)
    total = weighted_stage4_total(0.2, 4.0, float("nan"), float("nan"), 0.0, w)
    np.testing.assert_allclose(total, 0.2 + 0.05 * 4.0)


def test_curved_truth_linear_underfit_high_block():
    n = 600
    x = np.linspace(-1.0, 1.0, n)
    truth = 150.0 + 80.0 * x**2
    pred = truth + 40.0 * x
    block = gal_ap_block_residual_loss(pred, truth, block_px=DEFAULT_BLOCK_BIAS_PX)
    cosine = gal_ap_cosine_shape_diagnostic(pred, truth)
    assert block > 1.0
    assert np.isfinite(cosine)
