import os
import re

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from ai_extract.synthetic.generate import GenerationConfig, generate_chip
from ai_extract.batch_generate_spectra import run_batch as batch_run


def _repo_paths():
    root = os.path.join(os.path.dirname(__file__), "..", "ai_extract")
    return {
        "sn": os.path.join(root, "sn_input", os.listdir(os.path.join(root, "sn_input"))[0]),
        "gal": os.path.join(root, "gal_input", os.listdir(os.path.join(root, "gal_input"))[0]),
        "sky": os.path.join(root, "licksky.txt"),
        "blue_sens": os.path.join(root, "blue_sens.txt"),
    }


@pytest.mark.parametrize("sky_ratio", [0.5, 2.0])
def test_sky_ratio_scales_flux(tmp_path, sky_ratio):
    p = _repo_paths()
    rng = np.random.default_rng(99)
    cfg_a = GenerationConfig(
        sn_spectrum_path=p["sn"],
        gal_spectrum_path=p["gal"],
        sky_spectrum_path=p["sky"],
        sensitivity_path=p["blue_sens"],
        output_fits=str(tmp_path / "a.fits"),
        truth_fits=str(tmp_path / "a_truth.fits"),
        wave_start=3500,
        wave_end=5550,
        x_size=200,
        y_size=80,
        sn_scale=100.0,
        snr=50.0,
        sn_gal_ratio=1.0,
        sky_ratio=sky_ratio,
        seeing=2.0,
        sn_pos=40.0,
        gal_pos=50.0,
        rng=rng,
    )
    res = generate_chip(cfg_a)
    sky_flux = res.metadata["total_sky_flux"]
    sn_flux = res.metadata["total_sn_flux"]
    assert sky_flux == pytest.approx(sky_ratio * sn_flux, rel=0.05)


def test_sky_read_noise_nonzero():
    from ai_extract.synthetic.generate import sky_read_noise

    rng = np.random.default_rng(0)
    n = sky_read_noise(0.5, 0.5, 0.0, (32, 64), rng)
    assert np.std(n) > 0.1


def test_batch_id_format(tmp_path):
    batch_run(n=2, output_dir=str(tmp_path), seed=42)
    labels = pd.read_csv(tmp_path / "spectra" / "labels.csv")
    for col in ("blue_image", "red_image"):
        assert re.search(r"obs\d{4}[br]\.fits$", labels[col].iloc[0])
    assert (tmp_path / "spectra" / "obs0001b.fits").is_file()
    assert (tmp_path / "truth_spectra" / "obs0001b.txt").is_file()


def test_truth_fits_matches_chip(tmp_path):
    p = _repo_paths()
    out = tmp_path / "chip.fits"
    truth = tmp_path / "truth.fits"
    cfg = GenerationConfig(
        sn_spectrum_path=p["sn"],
        gal_spectrum_path=p["gal"],
        sky_spectrum_path=p["sky"],
        sensitivity_path=p["blue_sens"],
        output_fits=str(out),
        truth_fits=str(truth),
        wave_start=3500,
        wave_end=4000,
        x_size=100,
        y_size=40,
        sn_scale=10.0,
        snr=20.0,
        sn_gal_ratio=1.0,
        sky_ratio=1.0,
        seeing=2.0,
        sn_pos=20.0,
        gal_pos=25.0,
        rng=np.random.default_rng(1),
    )
    res = generate_chip(cfg)
    from_disk = fits.getdata(truth)
    np.testing.assert_allclose(from_disk, res.truth_1d, rtol=1e-5)
    assert res.gal_ap_1d is not None
    assert np.all(np.isfinite(res.gal_ap_1d))
