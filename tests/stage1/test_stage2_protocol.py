"""Stage 2 protocol: simulator truth + deploy anchor for ViT."""
import numpy as np
import torch

from ai_extract.training.simulator_truth_trace import (
    simulator_spine_pair_from_labels,
    vit_intermediate_spine_batch,
)
from ai_extract.training.trace_residual import trace_residual_loss


def test_simulator_spine_differs_when_center_differs():
    nx = 64
    bcd = np.array([0.5, 0.0, 0.0])
    y70, _ = simulator_spine_pair_from_labels(70.0, bcd, bcd, nx)
    y80, _ = simulator_spine_pair_from_labels(80.0, bcd, bcd, nx)
    assert not np.allclose(y70, y80)


def test_vit_intermediate_uses_center_pred_anchor():
    nx = 32
    cp = torch.tensor([75.0, 85.0])
    cy = torch.tensor([70.0, 80.0])
    bcd = torch.zeros(2, 3)
    y_cp_b, _ = vit_intermediate_spine_batch(cp, bcd, bcd, nx)
    y_cy_b, _ = vit_intermediate_spine_batch(cy, bcd, bcd, nx)
    assert not torch.allclose(y_cp_b, y_cy_b)


def test_trace_residual_zero_when_matched_at_respective_centers():
    center = torch.tensor([80.0])
    bcd = torch.tensor([[0.1, 0.0, 0.0]])
    loss = trace_residual_loss(center, bcd, bcd, center, bcd, bcd, nx=64)
    assert loss.item() < 1e-5
