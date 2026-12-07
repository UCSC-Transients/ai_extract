import torch

from ai_extract.models.spectrum_extraction_vit import SpectrumExtractionViT


def test_forward_all_heads():
    m = SpectrumExtractionViT(y_min=60.0, y_max=100.0)
    x = torch.randn(2, 8, 160, 1200)
    out = m(x)
    assert out.center_blue.shape == (2,)
    assert out.trace_blue.shape == (2, 3)
    assert out.width_pix.shape == (2,)
    assert out.b_sample.shape == (2, 4)
    assert out.peak_logits.shape == (2, 6)
    assert out.profile_map.shape == (2, 32, 160)
    assert (out.ap_low_blue < out.ap_high_blue).all()
