import numpy as np
import torch

from ai_extract.training.spatial_profile import (
    collapse_spatial_profile_2d,
    collapse_spatial_profile_batch,
)


def test_collapse_along_dispersion_axis():
    img = np.zeros((160, 1200))
    img[80, :] = 1.0
    prof = collapse_spatial_profile_2d(img, method="median")
    assert prof.shape == (160,)
    assert prof[80] == 1.0
    assert prof[0] == 0.0


def test_flat_default_batch():
    x = torch.zeros(2, 8, 160, 1200)
    y_row = 72
    x[:, 0, y_row, :] = 3.0
    prof = collapse_spatial_profile_batch(x, slice(0, 1), method="flat")
    assert prof.shape == (2, 160)
    assert prof[0].argmax().item() == y_row


def test_batch_sum_method():
    x = torch.zeros(2, 4, 160, 1200)
    x[:, 0, 50, :] = 1.0
    prof = collapse_spatial_profile_batch(x, slice(0, 4), method="sum")
    assert prof.shape == (2, 160)
    assert prof[0, 50] == 1200.0
