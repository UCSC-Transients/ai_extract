"""SN/galaxy flux scaling: Poisson inject, analytic truths, apall agreement."""
from __future__ import annotations

import numpy as np
from astropy.io import fits

from ai_extract.synthetic.generate import expected_inject_1d_into_2d, inject_1d_into_2d
from ai_extract.training.galaxy_aperture import (
    aperture_flux_2d,
    aperture_flux_from_profile,
    gal_ap_truth_from_profile,
    sn_ap_truth_from_profile,
)
from ai_extract.training.stage4_extraction import trace_params_to_apall_dict
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.training.truth_geometry import legendre_spine_y
from ai_extract.utils.simple_apall import run_apall


def test_poisson_inject_mean_matches_expected():
    ny, nx = 80, 200
    spec = np.full(nx, 200.0)
    trace = np.full(nx, 40.0)
    expected = expected_inject_1d_into_2d(spec, 0.0, ny, 3.0, trace=trace, fudge=2.0)
    draws = [
        inject_1d_into_2d(spec, 0.0, ny, 3.0, trace=trace, fudge=2.0, rng=np.random.default_rng(i))
        for i in range(200)
    ]
    mean_draw = np.mean(draws, axis=0)
    mask = expected > 0.05
    z = (mean_draw[mask] - expected[mask]) / np.sqrt(expected[mask]/len(draws))
    assert abs(float(z.mean())) < .1
    assert .8 < float(z.std()) < 1.2
    assert np.mean(np.abs(z)<3.) > .99
    np.testing.assert_allclose(mean_draw.sum(), expected.sum(), rtol=0.02)


def test_sn_ap_truth_matches_apall_on_expected_sn_only_image(tmp_path):
    ny, nx = 160, 300
    sn_pos = 80.0
    trace_bcd = (0.12, -0.05, 0.02)
    sn_trace = legendre_spine_y(sn_pos, trace_bcd, nx)
    sn_spec = np.linspace(100.0, 200.0, nx)
    seeing_pix = 2.0
    fudge = 1.5
    width = 1.0

    sn_truth = sn_ap_truth_from_profile(
        sn_spec=sn_spec,
        sn_trace=sn_trace,
        seeing_fwhm_pix=seeing_pix,
        fudge=fudge,
        ny=ny,
        aperture_width_px=width,
    )
    sn_2d = expected_inject_1d_into_2d(
        sn_spec, sn_pos, ny, seeing_pix, trace=sn_trace, fudge=fudge
    )
    fits_path = tmp_path / "sn_only.fits"
    fits.PrimaryHDU(sn_2d.astype(np.float32)).writeto(fits_path, overwrite=True)

    params = trace_params_to_apall_dict(
        TraceFinderParams(),
        center_px=sn_pos,
        width_px=width,
        b_sample=[-25.0, -10.0, 10.0, 25.0],
        nx=nx,
        legendre_bcd=trace_bcd,
    )
    out_txt = tmp_path / "spec.txt"
    extracted, _, _ = run_apall(str(fits_path), params, str(out_txt), plot=False)
    np.testing.assert_allclose(extracted, sn_truth, rtol=0.02)


def test_bg_aperture_truth_decomposes_gal_plus_sky():
    ny, nx = 80, 120
    x_norm = np.linspace(-1, 1, nx)
    trace = 0.08 * x_norm
    sn_trace = 40.0 + trace - np.mean(trace)
    gal_trace = 46.0 + trace - np.mean(trace)
    gal_spec = np.linspace(4.0, 10.0, nx)
    sky_spec = np.full(nx, 25.0)

    gal_2d = expected_inject_1d_into_2d(gal_spec, 0.0, ny, 3.0, trace=gal_trace)
    sky_2d = np.broadcast_to(sky_spec, (ny, nx)).astype(np.float64)
    bg_2d = gal_2d + sky_2d

    gal_ap = gal_ap_truth_from_profile(
        gal_spec=gal_spec,
        sn_trace=sn_trace,
        gal_trace=gal_trace,
        gal_fwhm_pix=3.0,
        ny=ny,
    )
    bg_ap = aperture_flux_2d(bg_2d, sn_trace, 1.0)
    sky_ap = bg_ap - gal_ap
    sky_ap_direct = aperture_flux_2d(sky_2d, sn_trace, 1.0)
    np.testing.assert_allclose(sky_ap, sky_ap_direct, rtol=1e-10)


def test_aperture_flux_from_profile_matches_expected_2d_aperture():
    ny, nx = 100, 150
    trace = np.linspace(48.0, 52.0, nx)
    spec = np.linspace(1.0, 8.0, nx)
    img = expected_inject_1d_into_2d(spec, 0.0, ny, 2.5, trace=trace, fudge=1.7)
    from_profile = aperture_flux_from_profile(
        spec=spec,
        object_trace=trace,
        aperture_trace=trace,
        profile_fwhm_pix=2.5,
        ny=ny,
        fudge=1.7,
    )
    from_2d = aperture_flux_2d(img, trace, 1.0)
    np.testing.assert_allclose(from_profile, from_2d, rtol=1e-10)
