"""Background band clearance rules (aperture-relative only)."""
from __future__ import annotations

from ai_extract.training.bg_sample_constraints import (
    aperture_edges,
    asymmetric_aperture_edges,
    project_bg_sample,
)


def test_project_bg_sample_rules_at_1px_width():
    ap_low, ap_high = aperture_edges(1.0)
    assert ap_low == -0.5
    assert ap_high == 0.5
    b = project_bg_sample(1.0, [-4.0, -2.0, 2.0, 4.0])
    assert b[0] < b[1] - 1.0
    assert b[1] < ap_low - 1.0
    assert b[2] > ap_high + 1.0
    assert b[3] > b[2] + 1.0


def test_project_bg_sample_clamps_too_close():
    ap_low, ap_high = aperture_edges(1.0)
    b = project_bg_sample(1.0, [-1.0, -1.0, 1.0, 1.0])
    assert b[1] < ap_low - 1.0
    assert b[2] > ap_high + 1.0


def test_project_bg_sample_asymmetric():
    b = project_bg_sample(4.5, [-30.0, -12.0, 12.0, 30.0], ap_low_px=1.5, ap_high_px=3.0)
    ap_low, ap_high = asymmetric_aperture_edges(1.5, 3.0)
    assert b[1] < ap_low - 1.0
    assert b[2] > ap_high + 1.0
