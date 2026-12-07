"""Trace curve residual loss."""
import torch

from ai_extract.training.trace_residual import trace_residual_loss, trace_spine_y_batch


def test_zero_residual_when_coeffs_match():
    center = torch.tensor([80.0, 82.0])
    bcd = torch.tensor([[0.1, 0.0, 0.0], [0.2, -0.05, 0.01]])
    loss = trace_residual_loss(center, bcd, bcd, center, bcd, bcd, nx=64)
    assert loss.item() < 1e-5


def test_spine_uses_center_anchor():
    center = torch.tensor([70.0])
    bcd = torch.zeros(1, 3)
    y = trace_spine_y_batch(center, bcd, nx=32)
    assert y.shape == (1, 32)
    assert abs(y.mean().item() - 70.0) < 0.5
