"""Saved synthetic background components for training-only diagnostics."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ai_extract.synthetic.generate import GAL_SPEC_TRUTH_SUFFIX, PIXEL_SCALE, SKY_SPEC_TRUTH_SUFFIX, _interp_spectrum
from ai_extract.training.galaxy_aperture import (
    convolved_gal_profile,
    gal_fwhm_pix_from_row,
    seeing_fwhm_pix_from_row,
    simulator_trace_pair_from_row,
)
from ai_extract.training.stage4_extraction import resolve_mixed_id_path


@dataclass(frozen=True)
class ForwardBgTruth1d:
    """Known 1D inputs to the spatial bg truth model (no inversion from FITS/apertures)."""

    sky_counts: np.ndarray
    gal_amplitude: np.ndarray
    gal_trace: np.ndarray
    gal_fwhm_pix: float
    seeing_fwhm_pix: float
    sky_mode: str
    sky_tilt_span_px: float
    background_pixels: np.ndarray | None = None
    sky_pixels: np.ndarray | None = None


def forward_bg_truth_1d(*, data_root, row, arm, nx, sky_spectrum_path):
    """Compatibility name: load saved background pixels; never infer a host model."""
    from astropy.io import fits
    rel = str(row[f"{arm}_bg_truth"])
    bg = fits.getdata(resolve_mixed_id_path(data_root, rel)).astype(float)
    sky = fits.getdata(resolve_mixed_id_path(data_root, rel.replace("_bg.fits", "_sky.fits"))).astype(float)
    _, gal_trace = simulator_trace_pair_from_row(row, arm, nx)
    return ForwardBgTruth1d(sky.mean(axis=0), (bg-sky).sum(axis=0), gal_trace,
        gal_fwhm_pix_from_row(row), seeing_fwhm_pix_from_row(row), str(row.get("sky_mode","tilt")),
        float(row.get("sky_tilt_span_px", .5)), background_pixels=bg, sky_pixels=sky)


def sky_level_at(
    forward: ForwardBgTruth1d,
    *,
    x_col: int,
    y_row: float,
    ny: int,
    nx: int,
) -> float:
    """Known sky counts at spatial row ``y_row`` and dispersion column ``x_col``."""
    x_col = int(x_col)
    if forward.sky_pixels is not None:
        return float(np.interp(y_row, np.arange(ny), forward.sky_pixels[:,x_col]))
    spec = forward.sky_counts
    if forward.sky_mode == "column":
        return float(spec[x_col])
    if ny < 2:
        return float(spec[x_col])
    tilt_offset = -float(forward.sky_tilt_span_px) * float(y_row) / float(ny - 1)
    x_query = float(x_col) + tilt_offset
    x_src = np.arange(int(nx), dtype=np.float64)
    return float(np.interp(x_query, x_src, spec, left=0.0, right=0.0))


def analytic_bg_truth_at_offset(
    y_offset: float | np.ndarray,
    *,
    forward: ForwardBgTruth1d,
    x_col: int,
    sn_trace_y: float,
    ny: int,
    nx: int,
    psf_nsig: float = 3.0,
) -> float | np.ndarray:
    """
    Known synthetic bg at trace-centered offset.

    ``g(y′) = S(y, λ) + a(λ) φ_conv(y)`` with ``a = gal_spec`` from simulation
    (not inverted from aperture flux or FITS pixels).
    """
    yo = np.asarray(y_offset, dtype=np.float64)
    scalar = yo.ndim == 0
    yo = yo.ravel()
    x_col = int(x_col)
    y_abs = float(sn_trace_y) + yo
    if forward.background_pixels is not None:
        value = np.interp(y_abs, np.arange(ny), forward.background_pixels[:,x_col])
        return float(value[0]) if scalar else value.reshape(np.asarray(y_offset).shape)
    # Analytic synthetic-fixture fallback, not used by training on generated files.
    gal_trace_y = float(forward.gal_trace[x_col])
    amp = float(forward.gal_amplitude[x_col])
    prof = convolved_gal_profile(
        y_abs,
        gal_trace_y,
        forward.gal_fwhm_pix,
        forward.seeing_fwhm_pix,
        psf_nsig=psf_nsig,
    )
    if ny < 1:
        ny = 1
    sky = np.array(
        [sky_level_at(forward, x_col=x_col, y_row=float(y), ny=ny, nx=nx) for y in y_abs],
        dtype=np.float64,
    )
    out = sky + amp * prof
    if scalar:
        return float(out[0])
    return out.reshape(np.asarray(y_offset).shape)
