"""Residual percentile gate logic."""
import numpy as np

from ai_extract.training.residual_gates import (
    ResidualGateSpec,
    check_spectrum_residuals,
    summarize_gate_results,
)


def test_all_pass_tiny_residuals():
    r = np.full(100, 0.1)
    s = check_spectrum_residuals(r, ResidualGateSpec())
    assert not s.fail_80 and not s.fail_90 and not s.fail_95 and not s.fail_100


def test_fail_80_when_scalar_above_0_2():
    r = np.array([0.25])
    s = check_spectrum_residuals(r, ResidualGateSpec())
    assert s.fail_80 and not s.fail_90


def test_summarize_zero_outliers_80_90():
    good = check_spectrum_residuals(np.full(50, 0.1), ResidualGateSpec())
    bad = check_spectrum_residuals(np.array([0.5]), ResidualGateSpec())
    rep = summarize_gate_results([good, good], ResidualGateSpec())
    assert rep.n_outliers_80 == 0
    rep2 = summarize_gate_results([good, bad], ResidualGateSpec())
    assert rep2.n_outliers_80 == 1
