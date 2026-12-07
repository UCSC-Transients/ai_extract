"""Stage 3 direct label supervision (no apall)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ai_extract.train_stage3_spectrum import label_geometry_loss, trace_curve_chi2


def test_trace_curve_chi2_zero_for_matching_coeffs():
    bcd = torch.tensor([[0.1, -0.2, 0.05]])
    assert float(trace_curve_chi2(bcd, bcd).item()) < 1e-8


def test_label_geometry_loss_matches_center_and_trace():
    huber = nn.SmoothL1Loss(beta=1.0)
    cb = torch.tensor(80.0, requires_grad=True)
    cr = torch.tensor(82.0, requires_grad=True)
    tb = torch.tensor([0.0, 0.1, -0.1], requires_grad=True)
    tr = torch.tensor([0.0, 0.2, 0.0], requires_grad=True)
    center_t = torch.tensor(80.0)
    trace_bt = torch.tensor([0.0, 0.1, -0.1])
    trace_rt = torch.tensor([0.0, 0.0, 0.0])
    loss = label_geometry_loss(
        cb=cb,
        cr=cr,
        tb=tb,
        tr=tr,
        center_t=center_t,
        trace_bt=trace_bt,
        trace_rt=trace_rt,
        huber=huber,
        w_center=1.0,
        w_trace=1.0,
        freeze_centers=False,
        freeze_trace=False,
    )
    loss.backward()
    assert cb.grad is not None
    assert float(loss.item()) > 0.0
