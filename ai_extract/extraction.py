"""Native-grid spectral extraction from supplied trace/profile/background products.

No scene, instrument, source-spectrum, or host forward model is inferred here.
Rows are spatial pixels; columns are dispersion pixels. Bad-mask True excludes
a pixel. Variance has squared input-count units. Profiles encode fractions of
the target flux in each spatial pixel and are normalized before masking.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai_extract.measurement import MEASUREMENT_VERSION


def aperture_coverage(ny: int, trace: np.ndarray, low: float, high: float) -> np.ndarray:
    """Fraction of each pixel inside [trace-low, trace+high], pixel centers at integers."""
    if low <= 0 or high <= 0 or not np.isfinite([low, high]).all():
        raise ValueError("Aperture edges must be positive finite distances")
    y = np.arange(ny, dtype=float)[:, None]
    return np.clip(np.minimum(y + .5, trace[None, :] + high)
                   - np.maximum(y - .5, trace[None, :] - low), 0, 1)


@dataclass
class ExtractedSpectrum:
    flux: np.ndarray
    variance: np.ndarray
    inverse_variance: np.ndarray
    valid: np.ndarray
    trace: np.ndarray
    profile: np.ndarray | None
    background: np.ndarray
    weights: np.ndarray
    metadata: dict


def extract_selected(
    image: np.ndarray, variance: np.ndarray, *, trace: np.ndarray,
    target_id: str, background: np.ndarray, bad_mask: np.ndarray | None = None,
    profile: np.ndarray | None = None, method: str = "optimal",
    ap_low: float = 4., ap_high: float = 4.,
    background_flux_variance: np.ndarray | None = None,
) -> ExtractedSpectrum:
    """Extract exactly the supplied target without searching for a different object.

    ``optimal`` uses a supplied, detector-normalized spatial profile and returns
    its integrated detector flux. Aperture fractions are continuous information
    weights; variance propagates the actual resulting linear weights.
    ``sum`` returns the fractional-pixel aperture sum, with no aperture correction.
    ``background_flux_variance`` optionally supplies propagated 1D background-fit
    variance including pixel correlations; otherwise variance is conditional on
    the supplied background. Correlated input-pixel noise is not modeled.
    """
    if not target_id or not str(target_id).strip():
        raise ValueError("An explicit target identifier is required")
    data = np.asarray(image, dtype=float)
    var = np.asarray(variance, dtype=float)
    bg = np.asarray(background, dtype=float)
    trace = np.asarray(trace, dtype=float)
    if data.ndim != 2 or var.shape != data.shape or bg.shape != data.shape:
        raise ValueError("image, variance, and background must have identical 2D shapes")
    ny, nx = data.shape
    if trace.shape != (nx,) or not np.isfinite(trace).all():
        raise ValueError("trace must be a finite spatial coordinate for every column")
    bad = np.zeros_like(data, dtype=bool) if bad_mask is None else np.asarray(bad_mask, dtype=bool)
    if bad.shape != data.shape:
        raise ValueError("Bad-pixel mask shape mismatch")
    good = (~bad) & np.isfinite(data) & np.isfinite(bg) & np.isfinite(var) & (var > 0)
    coverage = aperture_coverage(ny, trace, ap_low, ap_high)
    valid = (trace - ap_low >= -.5) & (trace + ap_high <= ny - .5)
    diff = np.where(good, data-bg, 0.)
    safe_var = np.where(good, var, 0.)
    if method == "sum":
        weights = coverage * good
        # Do not silently turn missing aperture pixels into measured zero flux.
        valid &= ~np.any((coverage > 0) & ~good, axis=0)
        used_profile = None
    elif method == "optimal":
        p = np.asarray(profile, dtype=float)
        if p.shape != data.shape or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Optimal extraction requires a finite nonnegative spatial profile")
        norm = p.sum(axis=0)
        if (norm <= 0).any():
            raise ValueError("Every spatial profile must have nonzero integral")
        p = p / norm[None, :]
        ivar = np.divide(1., var, out=np.zeros_like(var), where=good)
        denom = (coverage * p*p * ivar).sum(axis=0)
        weights = np.divide(coverage*p*ivar, denom[None, :],
                            out=np.zeros_like(data), where=denom[None, :] > 0)
        valid &= denom > 0
        used_profile = p
    else:
        raise ValueError("method must be 'sum' or 'optimal'")
    flux = (weights * diff).sum(axis=0)
    out_var = (weights**2 * safe_var).sum(axis=0)
    if background_flux_variance is not None:
        bg_var = np.asarray(background_flux_variance, dtype=float)
        if bg_var.shape != (nx,) or not np.isfinite(bg_var).all() or (bg_var < 0).any():
            raise ValueError("Background flux variance must be finite, nonnegative, and length nx")
        out_var += bg_var
    valid &= np.isfinite(flux) & np.isfinite(out_var) & (out_var > 0)
    flux = np.where(valid, flux, np.nan)
    out_var = np.where(valid, out_var, np.inf)
    ivar = np.divide(1., out_var, out=np.zeros_like(out_var), where=valid)
    return ExtractedSpectrum(flux, out_var, ivar, valid, trace.copy(), used_profile,
                             bg.copy(), weights, {
        "contract": MEASUREMENT_VERSION, "target_id": str(target_id), "method": method,
        "flux_units": "input detector counts per dispersion pixel",
        "flux_definition": "detector-profile integral" if method == "optimal" else "aperture sum",
        "ap_low": ap_low, "ap_high": ap_high, "coordinate_origin": 0,
        "background_uncertainty": "included" if background_flux_variance is not None else "conditional",
        "input_pixel_covariance": "diagonal", "target_reselection": False,
    })
