import os

import numpy as np
from astropy.io import fits

from ai_extract.utils.paths import resolve_data_path


def test_resolve_3digit_to_4digit(tmp_path):
    spectra = tmp_path / "spectra"
    spectra.mkdir()
    data = np.zeros((10, 20), dtype=np.float32)
    fits.PrimaryHDU(data).writeto(spectra / "obs0001b.fits", overwrite=True)
    resolved = resolve_data_path(str(tmp_path), "spectra/obs001b.fits")
    assert resolved.endswith("obs0001b.fits")
    assert os.path.isfile(resolved)
