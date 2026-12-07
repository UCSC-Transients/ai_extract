import os

import torch

from ai_extract.spectrum_2d_dataset import Spectrum2DDataset


def test_load_shape(tiny_fits_pair):
    ds = Spectrum2DDataset(
        os.path.join(tiny_fits_pair, "input_params.csv"),
        str(tiny_fits_pair),
    )

    blue, red = ds[0]
    assert blue.shape == (4, 160, 1200)
    assert red.shape == (4, 160, 1200)
    assert torch.isfinite(blue).all()
    assert torch.isfinite(red).all()
