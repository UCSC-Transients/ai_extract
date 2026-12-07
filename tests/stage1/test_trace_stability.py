"""Trace spine stability gates."""
import numpy as np

from ai_extract.training.trace_stability import (
    TraceStabilitySpec,
    assess_trace_find_result,
    assess_trace_spine,
)


def test_rejects_off_chip():
    y = np.linspace(-5, 5, 50)
    r = assess_trace_spine(y, TraceStabilitySpec())
    assert not r.valid
    assert r.reason == "off_chip"


def test_rejects_span_over_20px():
    y = np.linspace(70, 95, 100)
    r = assess_trace_spine(y, TraceStabilitySpec(max_y_span_px=20.0))
    assert not r.valid
    assert "span" in r.reason


def test_accepts_mild_curvature():
    y = 80.0 + 0.05 * np.arange(120)
    r = assess_trace_spine(y, TraceStabilitySpec())
    assert r.valid


def test_rejects_insufficient_samples():
    y = np.full(1200, 81.5)
    r = assess_trace_find_result(
        leg_coeff=None,
        y_spine=y,
        n_column_samples=1,
        t_order=3,
        center_guess=81.5,
    )
    assert not r.valid
    assert r.reason == "insufficient_samples"
