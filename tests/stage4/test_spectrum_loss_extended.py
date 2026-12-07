import torch

from ai_extract.models.stage3_spectrum_loss import spectrum_loss


def test_oversubtraction_penalty_fires():
    truth = torch.linspace(10.0, 20.0, 120)
    pred = truth - 5.0
    err = torch.ones_like(truth) * 2.0
    parts = spectrum_loss(
        pred,
        truth,
        err,
        w_neg=0.0,
        w_oversub=1.0,
        w_neg_resid=1.0,
        neg_resid_clip=1.0,
    )
    assert parts["oversub"].item() > 0.1
    assert parts["neg_resid"].item() > 0.1
