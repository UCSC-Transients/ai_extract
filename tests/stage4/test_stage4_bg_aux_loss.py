"""Stage 4 auxiliary background loss terms."""
from __future__ import annotations

import numpy as np

from ai_extract.training.stage4_bg_aux_loss import (
    HF_ROUGHNESS_CAP,
    bg_band_width_penalty,
    bg_hf_roughness_loss,
)
from ai_extract.training.stage4_bg_loss import Stage4LossWeights, weighted_stage4_total


def test_bg_hf_roughness_zero_for_constant_residual():
    n = 200
    truth = np.linspace(100.0, 110.0, n)
    ext = truth.copy()
    assert bg_hf_roughness_loss(ext, truth) == 0.0


def test_bg_hf_roughness_positive_for_column_jitter():
    n = 200
    rng = np.random.default_rng(0)
    truth = np.full(n, 50.0)
    ext = truth + rng.normal(0.0, 5.0, n)
    smooth = float(bg_hf_roughness_loss(truth, truth))
    noisy = float(bg_hf_roughness_loss(ext, truth))
    assert noisy > smooth
    assert noisy > 0.0


def test_bg_hf_roughness_normalized_near_one_for_white_noise():
    n = 400
    rng = np.random.default_rng(1)
    truth = np.linspace(100.0, 110.0, n)
    ext = truth + rng.normal(0.0, 20.0, n)
    hf = float(bg_hf_roughness_loss(ext, truth))
    assert 0.3 < hf < 3.0


def test_bg_hf_roughness_capped_for_column_spikes():
    n = 400
    truth = np.linspace(1000.0, 1100.0, n)
    ext = truth.copy()
    ext[::2] += 5000.0
    hf = float(bg_hf_roughness_loss(ext, truth))
    assert hf <= HF_ROUGHNESS_CAP + 1e-6


def test_bg_band_width_penalty_at_floor():
    pen, lo, hi = bg_band_width_penalty([-10.0, -9.0, 9.0, 10.0], min_band_px=3.0)
    assert lo == 1.0
    assert hi == 1.0
    assert pen == (3.0 - 1.0) ** 2 * 2


def test_bg_band_width_penalty_zero_when_wide_enough():
    pen, lo, hi = bg_band_width_penalty([-20.0, -15.0, 15.0, 20.0], min_band_px=3.0)
    assert lo == 5.0
    assert hi == 5.0
    assert pen == 0.0


def test_bg_band_width_penalty_zero_at_projection_floor():
    pen, lo, hi = bg_band_width_penalty([-10.0, -9.0, 9.0, 10.0], min_band_px=1.0)
    assert lo == 1.0
    assert hi == 1.0
    assert pen == 0.0


def test_weighted_stage4_includes_aux_terms():
    w = Stage4LossWeights(gal_ap=1.0, bg_hf_roughness=10.0, bg_band_width=0.5)
    total = weighted_stage4_total(2.0, float("nan"), 1.5, float("nan"), 18.0, w)
    assert total == 2.0 + 10.0 * 1.5 + 0.5 * 18.0
