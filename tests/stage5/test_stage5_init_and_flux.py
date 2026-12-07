"""Stage 5 init checkpoint resolution and flux metric edge cases."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ai_extract.training.paths import resolve_checkpoint
from ai_extract.training.sn_spectrum_aperture_loss import (
    sn_spectrum_flux_loss,
    sn_spectrum_pair_loss,
    stage5_skip_sample,
)
from ai_extract.training.stage5_trainer import Stage5Config, Stage5Trainer


def test_resolve_checkpoint_honors_explicit_path(tmp_path):
  explicit = tmp_path / "stage4_bsample_best_bg.pt"
  explicit.touch()
  p = resolve_checkpoint(4, str(explicit))
  assert p.is_file(), p
  assert p.name == "stage4_bsample_best_bg.pt"


def test_stage5_trainer_uses_explicit_checkpoint(tmp_path):
  explicit = tmp_path / "stage4_bsample_best_bg.pt"
  explicit.touch()
  cfg = Stage5Config(oracle_training=True, root="", init_checkpoint=str(explicit))
  trainer = Stage5Trainer(cfg)
  p = trainer._resolve_stage4_init_checkpoint()
  assert p.name == "stage4_bsample_best_bg.pt"
  assert p.is_file()


def test_flux_loss_penalizes_negative_extractions():
  n = 200
  truth = np.linspace(80.0, 120.0, n)
  ext = -0.5 * np.ones(n)
  mask = np.ones(n, dtype=bool)
  l_flux, ratio, skipped = sn_spectrum_flux_loss(ext, truth, mask)
  assert not skipped
  assert l_flux > 1.0
  assert ratio < 0


def test_pair_loss_retains_oversubtraction():
  n = 300
  t = np.linspace(60.0, 140.0, n)
  bad = -np.ones(n)
  metrics = sn_spectrum_pair_loss(blue_ext=t, red_ext=bad, blue_truth=t, red_truth=t)
  assert not metrics["flux_skipped"]
  assert not stage5_skip_sample(metrics)
  assert metrics["L_total"] > 0
  assert math.isfinite(metrics["L_shape"])
