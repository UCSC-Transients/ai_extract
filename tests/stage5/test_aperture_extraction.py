"""Stage 5 Phase 0: asymmetric aperture + Horne extraction."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from ai_extract.synthetic.generate import expected_inject_1d_into_2d
from ai_extract.training.galaxy_aperture import (
    GAL_AP_TRUTH_WIDTH_PX,
    aperture_flux_2d,
    sn_ap_truth_from_profile,
)
from ai_extract.training.stage4_extraction import trace_params_to_apall_dict
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.training.truth_geometry import legendre_spine_y
from ai_extract.utils.aperture_extraction import (
    EXTRACTION_HORNE,
    EXTRACTION_SUM,
    resolve_aperture_params,
)
from ai_extract.utils.simple_apall import run_apall


def _sn_only_apall_params(
    *,
    sn_pos: float,
    trace_bcd: tuple[float, float, float],
    nx: int,
    width: float | None = None,
    ap_low: float | None = None,
    ap_high: float | None = None,
    seeing_fwhm_pix: float = 2.0,
    extraction_method: str = EXTRACTION_SUM,
) -> dict:
    if ap_low is not None and ap_high is not None:
        width_px = ap_low + ap_high
    else:
        width_px = width if width is not None else 1.0
    params = trace_params_to_apall_dict(
        TraceFinderParams(),
        center_px=sn_pos,
        width_px=width_px,
        b_sample=[-30.0, -12.0, 12.0, 30.0],
        nx=nx,
        legendre_bcd=trace_bcd,
    )
    if ap_low is not None:
        params["ap_low"] = float(ap_low)
        params["ap_high"] = float(ap_high)
    params["seeing_fwhm_pix"] = float(seeing_fwhm_pix)
    params["extraction_method"] = extraction_method
    params["gain"] = 1.0
    params["var_floor"] = 1.0
    return params


def test_resolve_aperture_params_symmetric_width():
    ap_low, ap_high, width = resolve_aperture_params({"width": 4.0})
    assert ap_low == pytest.approx(2.0)
    assert ap_high == pytest.approx(2.0)
    assert width == pytest.approx(4.0)


def test_resolve_aperture_params_asymmetric():
    ap_low, ap_high, width = resolve_aperture_params({"ap_low": 1.5, "ap_high": 3.0})
    assert ap_low == pytest.approx(1.5)
    assert ap_high == pytest.approx(3.0)
    assert width == pytest.approx(4.5)


def test_legacy_sum_extraction_unchanged(tmp_path):
    """Default sum mode still matches analytic truth at 1 px width."""
    ny, nx = 160, 300
    sn_pos = 80.0
    trace_bcd = (0.12, -0.05, 0.02)
    sn_trace = legendre_spine_y(sn_pos, trace_bcd, nx)
    sn_spec = np.linspace(100.0, 200.0, nx)
    seeing_pix = 2.0
    fudge = 1.5
    width = GAL_AP_TRUTH_WIDTH_PX

    sn_truth = sn_ap_truth_from_profile(
        sn_spec=sn_spec,
        sn_trace=sn_trace,
        seeing_fwhm_pix=seeing_pix,
        fudge=fudge,
        ny=ny,
        aperture_width_px=width,
        extraction_method=EXTRACTION_SUM,
    )
    sn_2d = expected_inject_1d_into_2d(
        sn_spec, sn_pos, ny, seeing_pix, trace=sn_trace, fudge=fudge
    )
    fits_path = tmp_path / "sn_only.fits"
    fits.PrimaryHDU(sn_2d.astype(np.float32)).writeto(fits_path, overwrite=True)

    params = _sn_only_apall_params(
        sn_pos=sn_pos,
        trace_bcd=trace_bcd,
        nx=nx,
        width=width,
        seeing_fwhm_pix=seeing_pix,
        extraction_method=EXTRACTION_SUM,
    )
    out_txt = tmp_path / "spec.txt"
    extracted, _, _ = run_apall(str(fits_path), params, str(out_txt), plot=False)
    np.testing.assert_allclose(extracted, sn_truth, rtol=0.02)


def test_horne_aperture_invariance_noiseless(tmp_path):
    """
    Horne optimal extraction: several apertures (all containing the PSF) yield
    the same spectrum as one fixed truth on a noiseless SN-only image.
    """
    ny, nx = 200, 400
    sn_pos = 100.0
    trace_bcd = (0.08, -0.03, 0.01)
    sn_trace = legendre_spine_y(sn_pos, trace_bcd, nx)
    sn_spec = np.linspace(80.0, 240.0, nx) + 20.0 * np.sin(np.linspace(0, 12, nx))
    seeing_pix = 2.0
    fudge = 1.5
    sigma_psf = seeing_pix / 2.355
    min_half = 3.0 * sigma_psf + 0.5

    sn_2d = expected_inject_1d_into_2d(
        sn_spec, sn_pos, ny, seeing_pix, trace=sn_trace, fudge=fudge
    )
    fits_path = tmp_path / "sn_only.fits"
    fits.PrimaryHDU(sn_2d.astype(np.float32)).writeto(fits_path, overwrite=True)

    truth = sn_ap_truth_from_profile(
        sn_spec=sn_spec,
        sn_trace=sn_trace,
        seeing_fwhm_pix=seeing_pix,
        fudge=fudge,
        ny=ny,
        ap_low=min_half,
        ap_high=min_half,
        extraction_method=EXTRACTION_HORNE,
    )

    aperture_cases = [
        {"ap_low": min_half, "ap_high": min_half},
        {"ap_low": min_half + 1.0, "ap_high": min_half + 1.0},
        {"ap_low": min_half + 2.0, "ap_high": min_half + 2.0},
    ]
    extracts = []
    for case in aperture_cases:
        params = _sn_only_apall_params(
            sn_pos=sn_pos,
            trace_bcd=trace_bcd,
            nx=nx,
            seeing_fwhm_pix=seeing_pix,
            extraction_method=EXTRACTION_HORNE,
            **case,
        )
        out_txt = tmp_path / f"spec_{case['ap_low']}_{case['ap_high']}.txt"
        extracted, _, _ = run_apall(str(fits_path), params, str(out_txt), plot=False)
        extracts.append(extracted)

    reference = extracts[0]
    for extracted in extracts[1:]:
        np.testing.assert_allclose(extracted, reference, rtol=2e-4, atol=5e-3)

    np.testing.assert_allclose(reference, truth, rtol=0.02)

    ref_2d = aperture_flux_2d(
        sn_2d,
        sn_trace,
        width_px=1.0,
        ap_low=min_half,
        ap_high=min_half,
        psf_sigma=seeing_pix / 2.355,
        extraction_method=EXTRACTION_HORNE,
    )
    np.testing.assert_allclose(ref_2d, truth, rtol=1e-10)


def test_asymmetric_ap_low_ap_high_edges(tmp_path):
    """ap_low/ap_high params shift extraction window relative to center."""
    ny, nx = 120, 200
    sn_pos = 60.0
    trace = np.full(nx, sn_pos)
    spec = np.full(nx, 50.0)
    seeing = 2.0
    img = expected_inject_1d_into_2d(spec, sn_pos, ny, seeing, trace=trace, fudge=1.0)
    fits_path = tmp_path / "flat.fits"
    fits.PrimaryHDU(img.astype(np.float32)).writeto(fits_path, overwrite=True)

    base = _sn_only_apall_params(
        sn_pos=sn_pos,
        trace_bcd=(0.0, 0.0, 0.0),
        nx=nx,
        ap_low=2.0,
        ap_high=2.0,
        seeing_fwhm_pix=seeing,
    )
    out0 = tmp_path / "sym.txt"
    sym, _, _ = run_apall(str(fits_path), base, str(out0), plot=False)

    asym = dict(base)
    asym["ap_low"] = 1.0
    asym["ap_high"] = 4.0
    out1 = tmp_path / "asym.txt"
    asym_spec, _, _ = run_apall(str(fits_path), asym, str(out1), plot=False)

    assert not np.allclose(sym, asym_spec, rtol=1e-6)
