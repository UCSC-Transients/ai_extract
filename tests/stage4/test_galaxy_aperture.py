import numpy as np

from ai_extract.training.galaxy_aperture import (
    aperture_flux_2d,
    gal_ap_truth_from_profile,
    galaxy_background_metrics,
)


def test_aperture_flux_constant_row():
    ny, nx = 40, 60
    img = np.ones((ny, nx), dtype=np.float32)
    trace = np.full(nx, ny / 2.0)
    flux = aperture_flux_2d(img, trace, width_px=2.0)
    assert flux.shape == (nx,)
    assert np.allclose(flux, 2.0, rtol=1e-5)


def test_gal_ap_truth_from_profile_matches_noiseless_2d_aperture():
    ny, nx = 80, 120
    y = np.arange(ny, dtype=np.float64)
    x_norm = np.linspace(-1, 1, nx)
    trace = 0.1 * x_norm
    sn_pos, gal_pos = 40.0, 48.0
    sn_trace = sn_pos + trace
    gal_trace = gal_pos + trace
    gal_spec = np.linspace(5.0, 15.0, nx)
    gal_fwhm = 3.0
    sigma = gal_fwhm / 2.355
    from scipy.special import erf
    dy = y[:, None] - gal_trace[None, :]
    psf = .5*(erf((dy+.5)/(sigma*np.sqrt(2))) - erf((dy-.5)/(sigma*np.sqrt(2))))
    psf /= psf.sum(axis=0)
    gal_2d = psf * gal_spec[None, :]
    from_aperture = aperture_flux_2d(gal_2d, sn_trace, width_px=1.0)
    from_profile = gal_ap_truth_from_profile(
        gal_spec=gal_spec,
        sn_trace=sn_trace,
        gal_trace=gal_trace,
        gal_fwhm_pix=gal_fwhm,
        ny=ny,
        aperture_width_px=1.0,
    )
    np.testing.assert_allclose(from_profile, from_aperture, rtol=1e-6, atol=1e-14)


def test_gal_ap_truth_from_profile_is_smooth_not_poisson():
    from ai_extract.synthetic.generate import expected_inject_1d_into_2d, inject_1d_into_2d

    ny, nx = 160, 400
    x_norm = np.linspace(-1, 1, nx)
    trace = 0.05 * x_norm
    sn_trace = 72.0 + trace
    gal_trace = 82.0 + trace
    gal_spec = np.full(nx, 12.0)
    rng = np.random.default_rng(0)
    gal_noisy = inject_1d_into_2d(gal_spec, 0.0, ny, 3.0, trace=gal_trace, rng=rng)
    from_poisson = aperture_flux_2d(gal_noisy, sn_trace, width_px=15.0)
    from_profile = gal_ap_truth_from_profile(
        gal_spec=gal_spec,
        sn_trace=sn_trace,
        gal_trace=gal_trace,
        gal_fwhm_pix=3.0,
        ny=ny,
        aperture_width_px=15.0,
    )
    assert np.std(np.diff(from_profile)) < np.std(np.diff(from_poisson))
    expected = expected_inject_1d_into_2d(gal_spec, 0.0, ny, 3.0, trace=gal_trace)
    from_expected = aperture_flux_2d(expected, sn_trace, width_px=15.0)
    np.testing.assert_allclose(from_profile, from_expected, rtol=1e-10)


def test_galaxy_background_metrics_perfect_bg():
    truth = np.array([10.0, 12.0, 8.0])
    gal = np.array([2.0, 1.0, 0.5])
    # Perfect extraction: extracted spectrum contains only SN truth
    extracted = truth
    m = galaxy_background_metrics(sn_truth=truth, sn_extracted=extracted, gal_ap_truth=gal)
    assert m["gal_bg_abs"] < 1e-9
    assert m["gal_bg_bias"] < 1e-9
