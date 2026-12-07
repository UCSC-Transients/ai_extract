"""Shared aperture profile weights and Horne / sum extraction (simple_apall + analytic truth)."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.special import ndtr
from ai_extract.extraction import aperture_coverage

EXTRACTION_SUM = "sum"
EXTRACTION_HORNE = "horne"


def resolve_aperture_params(params: dict) -> tuple[float, float, float]:
    """
    Resolve asymmetric aperture edges relative to trace **center** (pixels).

    Returns ``(ap_low, ap_high, width)`` where ``width = ap_low + ap_high``.
    ``ap_low`` / ``ap_high`` are positive distances below / above center.

    Fallback: symmetric ``width`` → ``ap_low = ap_high = width / 2``.
    Accepts aliases ``aplow`` / ``aphigh``.
    """
    if "ap_low" in params or "aplow" in params:
        ap_low = float(params.get("ap_low", params.get("aplow")))
        ap_high = float(params.get("ap_high", params.get("aphigh")))
    elif "width" in params:
        half = float(params["width"]) / 2.0
        ap_low = half
        ap_high = half
    else:
        ap_low = 1.25
        ap_high = 1.25
    if ap_low < 0.0 or ap_high < 0.0:
        raise ValueError(f"ap_low and ap_high must be non-negative, got {ap_low}, {ap_high}")
    return ap_low, ap_high, ap_low + ap_high


def resolve_psf_sigma(params: dict, ap_low: float, ap_high: float) -> float:
    """PSF sigma (px) for extraction profile; matches seeing when provided."""
    if "psf_sigma" in params:
        return max(float(params["psf_sigma"]), 1e-6)
    if "seeing_fwhm_pix" in params:
        return max(float(params["seeing_fwhm_pix"]) / 2.355, 1e-6)
    if "seeing_pix" in params:
        return max(float(params["seeing_pix"]) / 2.355, 1e-6)
    # Legacy simple_apall used ``width`` as the Gaussian scale in z = dy/width.
    if "width" in params and "ap_low" not in params and "aplow" not in params:
        return max(float(params["width"]), 1e-6)
    return max((ap_low + ap_high) / 2.0, 1e-6)


def resolve_extraction_method(params: dict) -> str:
    method = str(params.get("extraction_method", params.get("extract_method", EXTRACTION_SUM))).lower()
    if method in (EXTRACTION_HORNE, "optimal", "horne1986"):
        return EXTRACTION_HORNE
    if method != EXTRACTION_SUM:
        raise ValueError(f"Unknown extraction method: {method}")
    return EXTRACTION_SUM


def aperture_profile_weights(
    y: np.ndarray,
    trace_center_y: np.ndarray,
    ap_low: float,
    ap_high: float,
    psf_sigma: float,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """
    Pixel-integrated Gaussian fractions normalized over detector rows.

    Aperture coverage is applied separately; ``normalize`` is retained for API compatibility.
    """
    trace = np.asarray(trace_center_y, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    sigma = float(psf_sigma)
    if sigma <= 0:
        raise ValueError("PSF sigma must be positive")
    profile = ndtr((y+.5-trace)/sigma) - ndtr((y-.5-trace)/sigma)
    profile /= profile.sum(axis=0, keepdims=True)
    return profile


def horne_optimal_spectrum(sub_image, var_image, profile, *, coverage=None):
    """Integrated profile flux; var_image is variance, never standard deviation."""
    sub, var, prof = (np.asarray(x, dtype=float) for x in (sub_image, var_image, profile))
    if sub.shape != prof.shape or var.shape != sub.shape:
        raise ValueError("Image, variance, and profile shape mismatch")
    if not np.isfinite(prof).all() or (prof < 0).any() or (prof.sum(axis=0) <= 0).any():
        raise ValueError("Invalid extraction profile")
    prof = prof / prof.sum(axis=0, keepdims=True)
    cov = np.ones_like(prof) if coverage is None else np.asarray(coverage, dtype=float)
    good = np.isfinite(sub) & np.isfinite(var) & (var > 0)
    ivar = np.divide(1., var, out=np.zeros_like(var), where=good)
    den = (cov * prof**2 * ivar).sum(axis=0)
    weights = np.divide(cov*prof*ivar, den[None,:], out=np.zeros_like(prof), where=den[None,:]>0)
    flux = (weights * np.where(good, sub, 0.)).sum(axis=0)
    variance = (weights**2 * np.where(good, var, 0.)).sum(axis=0)
    return np.where(den>0, flux, np.nan), np.where(den>0, variance, np.inf)


def sum_weighted_spectrum(sub_image, aperture_weights, var_image):
    """Fractional aperture sum and propagated count variance (no normalization)."""
    weights = np.asarray(aperture_weights, dtype=float)
    sub, var = np.asarray(sub_image, dtype=float), np.asarray(var_image, dtype=float)
    good = np.isfinite(sub) & np.isfinite(var) & (var > 0)
    valid = ~np.any((weights > 0) & ~good, axis=0)
    flux = (weights * np.where(good, sub, 0.)).sum(axis=0)
    variance = (weights**2 * np.where(good, var, 0.)).sum(axis=0)
    return np.where(valid, flux, np.nan), np.where(valid, variance, np.inf)


def extract_spectrum_from_profile(sub_image, var_image, profile, *, method=EXTRACTION_SUM, coverage=None):
    if method == EXTRACTION_HORNE:
        return horne_optimal_spectrum(sub_image, var_image, profile, coverage=coverage)
    if method != EXTRACTION_SUM:
        raise ValueError(f"Unknown extraction method: {method}")
    return sum_weighted_spectrum(sub_image, coverage if coverage is not None else profile, var_image)


def aperture_validity_mask(
    trace_center_y: np.ndarray,
    ap_low: float,
    ap_high: float,
    ny: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column lower/upper y limits and valid flag."""
    trace = np.asarray(trace_center_y, dtype=np.float64).reshape(-1)
    lower = trace - float(ap_low)
    upper = trace + float(ap_high)
    valid = (lower >= -0.5) & (upper <= float(ny) - 0.5)
    return lower, upper, valid


def apply_aperture_validity(
    spectrum: np.ndarray,
    var_spectrum: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    spec = np.asarray(spectrum, dtype=np.float64).copy()
    var = np.asarray(var_spectrum, dtype=np.float64).copy()
    spec[~valid] = np.nan
    var[~valid] = np.inf
    return spec, var


def build_extraction_profile(
    ny: int,
    nx: int,
    trace_center_y: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, float, float, float, str, float]:
    """Return profile, ap_low, ap_high, width, method, psf_sigma."""
    ap_low, ap_high, width = resolve_aperture_params(params)
    psf_sigma = resolve_psf_sigma(params, ap_low, ap_high)
    method = resolve_extraction_method(params)
    y = np.arange(ny, dtype=np.float64)
    normalize = method == EXTRACTION_SUM
    profile = aperture_profile_weights(
        y,
        trace_center_y,
        ap_low,
        ap_high,
        psf_sigma,
        normalize=normalize,
    )
    if method == EXTRACTION_SUM:
        profile = aperture_coverage(ny, trace_center_y, ap_low, ap_high)
    if method == EXTRACTION_HORNE and np.all(profile <= 0.0):
        warnings.warn("Horne profile is all zero; check ap_low/ap_high vs trace", stacklevel=2)
    return profile, ap_low, ap_high, width, method, psf_sigma
