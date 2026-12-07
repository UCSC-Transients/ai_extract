import os

import pytest

from ai_extract.training.stage1_trainer import CenterSupervisedDataset


def test_dataset_len(tiny_fits_pair):
    ds = CenterSupervisedDataset(
        os.path.join(tiny_fits_pair, "input_params.csv"),
        str(tiny_fits_pair),
    )
    assert len(ds) == 1
    blue, red, targets = ds[0]
    assert targets.center_y.ndim == 0
    assert targets.center_y.item() == 80.0


def test_filters_out_of_range(tmp_path):
    (tmp_path / "spectra").mkdir(exist_ok=True)
    import numpy as np
    from astropy.io import fits

    for name in ("obs0001b.fits", "obs0001r.fits"):
        fits.PrimaryHDU(np.zeros((160, 1200), dtype=np.float32)).writeto(
            tmp_path / "spectra" / name, overwrite=True
        )
    import pandas as pd

    pd.DataFrame(
        [{"blue_image": "spectra/obs0001b.fits", "red_image": "spectra/obs0001r.fits", "center_y": 10.0, "seeing_arcsec": 2.0}]
    ).to_csv(tmp_path / "input_params.csv", index=False)
    with pytest.raises(ValueError):
        CenterSupervisedDataset(str(tmp_path / "input_params.csv"), str(tmp_path))
