"""bsample context and per-object variation."""
from __future__ import annotations

import torch

from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.training.stage4_trainer import set_stage4_trainable


def test_context_includes_signed_gal_sep():
    row = {"sn_gal_ratio": 0.5, "sn_pos": 80.0, "gal_pos": 95.0, "sky_ratio": 1.0}
    ctx = Stage3SpectrumViT.context_from_row(row, torch.device("cpu"))
    assert ctx.shape == (1, Stage3SpectrumViT.CONTEXT_DIM)
    assert float(ctx[0, 2]) > 0  # galaxy below SN in row coords
    assert float(ctx[0, 3]) > 0  # |sep|


def test_bsample_varies_with_context():
    m = Stage3SpectrumViT()
    m.eval()
    x = torch.randn(1, 8, 160, 1200)
    ctx_near = Stage3SpectrumViT.context_from_row(
        {"sn_gal_ratio": 1.0, "sn_pos": 80.0, "gal_pos": 82.0, "sky_ratio": 1.0},
        torch.device("cpu"),
    )
    ctx_far = Stage3SpectrumViT.context_from_row(
        {"sn_gal_ratio": 1.0, "sn_pos": 80.0, "gal_pos": 110.0, "sky_ratio": 1.0},
        torch.device("cpu"),
    )
    with torch.no_grad():
        b_near = m.forward_bsample_fixed_width(x, 1.0, context=ctx_near)
        b_far = m.forward_bsample_fixed_width(x, 1.0, context=ctx_far)
    assert not torch.allclose(b_near, b_far, atol=1e-5)


def test_bsample_profile_modules_trainable():
    m = Stage3SpectrumViT()
    set_stage4_trainable(m)
    assert any(p.requires_grad for n, p in m.named_parameters() if "profile_conv" in n)
    assert any(p.requires_grad for n, p in m.named_parameters() if "bsample_profile" in n)
    assert any(p.requires_grad for n, p in m.named_parameters() if "bsample_context_raw" in n)
    assert not any(p.requires_grad for n, p in m.named_parameters() if "fusion" in n)


def test_bsample_ignores_non_science_channels():
    m = Stage3SpectrumViT()
    m.eval()
    x = torch.randn(1, 8, 160, 1200)
    x2 = x.clone()
    x2[:, 1] = torch.randn_like(x2[:, 1])
    x2[:, 2] = torch.randn_like(x2[:, 2])
    ctx = Stage3SpectrumViT.context_from_row(
        {"sn_gal_ratio": 0.2, "sn_pos": 80.0, "gal_pos": 95.0, "sky_ratio": 10.0},
        torch.device("cpu"),
    )
    with torch.no_grad():
        b1 = m.forward_bsample_fixed_width(x, 1.0, context=ctx)
        b2 = m.forward_bsample_fixed_width(x2, 1.0, context=ctx)
    assert torch.allclose(b1, b2, atol=1e-5)


def test_bsample_varies_across_scenario_context_on_same_image():
    m = Stage3SpectrumViT()
    m.eval()
    x = torch.randn(1, 8, 160, 1200)
    ctx_host = Stage3SpectrumViT.context_from_row(
        {"sn_gal_ratio": 0.05, "sn_pos": 80.0, "gal_pos": 100.0, "sky_ratio": 1.0},
        torch.device("cpu"),
    )
    ctx_clean = Stage3SpectrumViT.context_from_row(
        {"sn_gal_ratio": 50.0, "sn_pos": 80.0, "gal_pos": 120.0, "sky_ratio": 1.0},
        torch.device("cpu"),
    )
    with torch.no_grad():
        b_host = m.forward_bsample_fixed_width(x, 1.0, context=ctx_host)
        b_clean = m.forward_bsample_fixed_width(x, 1.0, context=ctx_clean)
    assert float((b_host - b_clean).abs().max()) > 0.05
