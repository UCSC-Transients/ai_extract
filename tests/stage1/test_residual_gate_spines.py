"""True spines use label Legendre coeffs, not flat center_y."""
import numpy as np

from ai_extract.training.trace_residual import trace_spine_y_np


def test_true_spine_curved_when_trace_coeffs_nonzero():
    cy = 80.0
    bcd = np.array([2.0, -0.8, -1.5])
    y = trace_spine_y_np(cy, bcd, nx=128)
    assert not np.allclose(y, cy)
    assert y.max() - y.min() > 0.5


def test_deploy_pred_spine_curved_when_model_trace_nonzero():
    pred = 77.5
    bcd = np.array([1.5, -0.5, -1.0])
    y = trace_spine_y_np(pred, bcd, nx=128)
    assert not np.allclose(y, pred)
