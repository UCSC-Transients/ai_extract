"""bg_regime curriculum and labeling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ai_extract.synthetic.generate import (
    build_column_sky_image,
    build_tilted_sky_image_fast,
)
from ai_extract.training.stage4_bg_regime import (
    annotate_bg_regime_labels,
    bg_regime_mix_for_epoch,
    train_sampler_weights,
)


def test_bg_regime_mix_endpoints():
    m1 = bg_regime_mix_for_epoch(1)
    assert abs(m1["easy"] - 0.50) < 1e-6
    assert abs(m1["tough"] - 0.00) < 1e-6
    m10 = bg_regime_mix_for_epoch(10)
    assert abs(m10["default"] - 0.50) < 1e-6
    assert abs(m10["tough"] - 0.30) < 1e-6
    m15 = bg_regime_mix_for_epoch(15)
    assert abs(m15["tough"] - 0.60) < 1e-6
    m20 = bg_regime_mix_for_epoch(20)
    assert m20 == m15


def test_annotate_bg_regime_preserves_easy_soft():
    lab = pd.DataFrame(
        {
            "blue_image": ["a"],
            "bg_regime": ["easy"],
        }
    )
    out = annotate_bg_regime_labels(lab, tough_indices={0})
    assert out.iloc[0]["bg_regime"] == "easy"


def test_train_sampler_weights_target_mix():
    lab = pd.DataFrame({"bg_regime": ["easy", "easy", "tough"]})
    weights = train_sampler_weights(lab, [0, 1, 2], {"easy": 0.5, "soft": 0.0, "default": 0.0, "tough": 0.5})
    assert weights[0] > 0 and weights[1] > 0
    assert weights[2] > 0
    assert weights[0] == weights[1]


def test_build_column_sky_vertical():
    spec = np.linspace(1.0, 2.0, 100)
    img = build_column_sky_image(spec, ny=20, nx=100)
    assert img.shape == (20, 100)
    assert np.allclose(img[0], img[-1])


def test_build_sky_tilt_span():
    spec = np.ones(50)
    img = build_tilted_sky_image_fast(spec, ny=160, nx=50, tilt_span_px=2.0)
    assert img.shape == (160, 50)
