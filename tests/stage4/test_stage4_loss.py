"""Stage 4 weighted loss, sky-line RMS ratio metric, and galaxy-aperture shape loss."""
from __future__ import annotations

import numpy as np

from ai_extract.training.sky_line_metrics import sky_line_rms_ratio, sky_line_rms_ratio_loss
from ai_extract.training.stage4_bg_loss import Stage4LossWeights, weighted_stage4_total
from ai_extract.training.stage4_trainer import Stage4Config, Stage4Trainer


def test_sky_line_rms_ratio_ideal_one_for_perfect_extraction():
    truth = np.linspace(0.0, 10.0, 20)
    peaks = (5, 10, 15)
    ratio, rms_on, rms_off = sky_line_rms_ratio(truth, truth, peaks)
    assert ratio == 1.0
    assert rms_on == 0.0
    assert rms_off == 0.0


def test_sky_line_rms_ratio_above_one_when_line_artifacts_dominate():
    truth = np.full(20, 10.0)
    extracted = truth.copy()
    extracted[10] = 14.0
    extracted[7] = 10.5
    extracted[13] = 9.5
    peaks = (10,)
    ratio, rms_on, rms_off = sky_line_rms_ratio(extracted, truth, peaks)
    assert ratio > 1.0
    assert rms_on > rms_off


def test_sky_line_rms_ratio_loss_zero_at_one():
    truth = np.linspace(0.0, 10.0, 20)
    peaks = (5, 10, 15)
    loss, ratio = sky_line_rms_ratio_loss(truth, truth, peaks)
    assert ratio == 1.0
    assert loss == 0.0


def test_sky_line_rms_ratio_loss_positive_when_ratio_not_one():
    truth = np.full(20, 10.0)
    extracted = truth.copy()
    extracted[10] = 12.0
    extracted[7] = 10.5
    extracted[13] = 9.5
    loss, ratio = sky_line_rms_ratio_loss(extracted, truth, (10,))
    assert ratio != 1.0
    assert loss == (ratio - 1.0) ** 2
    assert loss > 0.0


def test_weighted_stage4_total_shape_and_sky():
    w = Stage4LossWeights(gal_ap=1.0, sky_line_ratio=0.05)
    total = weighted_stage4_total(0.5, 4.0, float("nan"), float("nan"), 0.0, w)
    np.testing.assert_allclose(total, 0.5 + 0.05 * 4.0)


def test_weighted_stage4_total_includes_center_column():
    w = Stage4LossWeights(gal_ap=1.0, bg_center_column=2.0)
    total = weighted_stage4_total(0.5, float("nan"), float("nan"), 1.25, 0.0, w)
    np.testing.assert_allclose(total, 0.5 + 2.0 * 1.25)


def test_loss_weights_gal_only_before_sky_epoch():
    cfg = Stage4Config(oracle_training=True, sky_only_after_epoch=8, bg_loss_weight=1.0, sky_line_ratio_weight=0.0)
    trainer = Stage4Trainer(cfg)
    w_early = trainer._loss_weights_for_epoch(0)
    w_late = trainer._loss_weights_for_epoch(8)
    assert w_early.sky_line_ratio == 0.0
    assert w_late.sky_line_ratio == 0.0
    assert w_early.bg_hf_roughness == cfg.bg_hf_roughness_weight
    assert w_early.bg_center_column == cfg.bg_center_column_weight
    assert w_early.bg_band_width == cfg.bg_band_width_weight


def test_ckpt_metric_uses_val_total_loss():
    cfg = Stage4Config(oracle_training=True, sky_line_ratio_weight=0.0, sky_only_after_epoch=8)
    trainer = Stage4Trainer(cfg)
    assert trainer._ckpt_metric(12.5) == 12.5


def test_sky_peaks_differ_blue_vs_red():
    from ai_extract.training.sky_line_metrics import (
        sky_line_peak_indices_blue,
        sky_line_peak_indices_red,
    )

    path = str(
        __import__("pathlib").Path(__file__).resolve().parents[2] / "ai_extract" / "licksky.txt"
    )
    nx = 1200
    pb = sky_line_peak_indices_blue(nx, path)
    pr = sky_line_peak_indices_red(nx, path)
    assert pb and pr
    assert pb != pr
