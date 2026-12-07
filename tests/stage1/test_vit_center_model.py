import torch

from ai_extract.models.stage1_center_only.vit_center_model import CenterViTWithProfiles


def test_forward_bounds():
    m = CenterViTWithProfiles(y_min=60.0, y_max=100.0)
    x = torch.randn(2, 8, 160, 1200)
    pb, pr = m(x)
    assert pb.shape == (2,)
    assert pr.shape == (2,)
    assert (pb >= 60).all() and (pb <= 100).all()
    assert (pr >= 60).all() and (pr <= 100).all()
