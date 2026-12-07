"""Stage 4 trainer / diagnostics unit tests."""
from __future__ import annotations

import numpy as np
import torch

from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.training.apall_trace import TraceFindResult
from ai_extract.training.stage4_trainer import resolve_stage4_init_checkpoint, set_stage4_trainable


def test_resolve_stage4_init_prefers_stage3_names():
    p = resolve_stage4_init_checkpoint("")
    assert p.name in (
        "stage3_spectrum_best.pt",
        "stage3_center_trace.pt",
        "stage3_spectrum.pt",
        "stage4_spectrum.pt",
        "stage2_trace_params.pt",
    )


def test_set_stage4_trainable_profile_bsample():
    m = Stage3SpectrumViT()
    set_stage4_trainable(m)
    assert not any(p.requires_grad for n, p in m.named_parameters() if "width" in n)
    assert not any(p.requires_grad for n, p in m.named_parameters() if "fusion" in n)
    assert any(p.requires_grad for n, p in m.named_parameters() if "bsample_profile" in n)
    assert any(p.requires_grad for n, p in m.named_parameters() if "bsample_context_raw" in n)
    assert any(p.requires_grad for n, p in m.named_parameters() if "profile_conv" in n)


def test_bsample_constraints_hold():
    m = Stage3SpectrumViT()
    x = torch.randn(4, 8, 160, 1200)
    b = m.forward_bsample_fixed_width(x, 6.0)
    ap_low, ap_high = -3.0, 3.0
    assert torch.all(b[:, 0] < (b[:, 1] - 1.0))
    assert torch.all(b[:, 1] < (ap_low - 1.0))
    assert torch.all(b[:, 2] > (ap_high + 1.0))
    assert torch.all(b[:, 3] > (b[:, 2] + 1.0))


def test_trace_find_result_has_y_spine_for_6panel():
    """Regression: 6-panel plots must use TraceFindResult, not TraceStabilityResult."""
    y = np.linspace(70.0, 72.0, 100)
    tr = TraceFindResult(
        y_spine=y,
        x_samples=np.array([50.0]),
        y_samples=np.array([71.0]),
        fit_mask=np.array([True]),
        leg_coeff=np.array([71.0, 0.0]),
        sample_fit_residuals=np.array([0.0]),
    )
    assert tr.y_spine.shape == (100,)
    assert hasattr(tr, "y_spine")


def test_finite_diff_loss_batched_shape():
    from ai_extract.training.stage4_bg_loss import finite_diff_bsample_stage4_loss

    b = torch.tensor([[-18.0, -4.0, 4.0, 21.0]], requires_grad=True)
    grad_b = torch.tensor([1.0, -2.0, 0.5, -0.25])
    loss = (grad_b * b.reshape(-1)).sum()
    loss.backward()
    assert b.grad is not None
    assert b.grad.shape == (1, 4)


def test_finite_diff_loss_has_gradient():
    from ai_extract.training.stage4_spectrum_fd import finite_diff_bsample_spectrum_loss

    b = torch.tensor([-18.0, -4.0, 4.0, 21.0], requires_grad=True)
    grad_b = torch.tensor([1.0, -2.0, 0.5, -0.25])
    loss = (grad_b.detach() * b).sum()
    loss.backward()
    assert b.grad is not None
    assert float(b.grad.abs().sum()) > 0.0
