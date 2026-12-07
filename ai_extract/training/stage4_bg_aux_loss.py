"""Auxiliary Stage 4 background terms: HF roughness and minimum band width."""
from __future__ import annotations

import numpy as np

from ai_extract.training.galaxy_aperture_shape_loss import continuum_mask

DEFAULT_MIN_BAND_PX = 1.0
# Cap normalized HF so a few column-spike frames cannot dominate FD training.
HF_ROUGHNESS_CAP = 25.0


def _hf_diff_noise_scale(residual: np.ndarray, diff: np.ndarray) -> float:
    """
    Expected ``mean(diff(r)^2)`` under i.i.d. noise.

    Uses both level and first-difference MAD so a smooth bias with sharp
    column steps does not divide by an artificially tiny scale.
    """
    r = np.asarray(residual, dtype=np.float64).ravel()
    dr = np.asarray(diff, dtype=np.float64).ravel()
    if r.size < 3 or dr.size < 1:
        return 1.0
    med_r = float(np.median(r))
    mad_r = float(np.median(np.abs(r - med_r)))
    med_dr = float(np.median(dr))
    mad_dr = float(np.median(np.abs(dr - med_dr)))
    sigma_r = max(mad_r * 1.4826, 1.0)
    sigma_dr = max(mad_dr * 1.4826, 1.0)
    sigma = max(sigma_r, sigma_dr)
    return max(2.0 * sigma * sigma, 1.0)


def bg_hf_roughness_loss(
    ext_bg: np.ndarray,
    bg_truth: np.ndarray,
    *,
    sky_ap: np.ndarray | None = None,
    gal_truth: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
) -> float:
    """
    Normalized mean squared first difference of ``ext_bg - bg_truth`` on the
    continuum mask (divided by ``2 sigma^2`` from the residual, like block loss).

    Penalizes column-to-column jitter from narrow background bands without
    duplicating the low-frequency block-residual shape term. Values near 1 are
    typical for noise-like residuals; structured HF overshoot drives the term up.
    """
    e = np.asarray(ext_bg, dtype=np.float64).ravel()
    t = np.asarray(bg_truth, dtype=np.float64).ravel()
    n = min(e.size, t.size)
    if n < 4:
        return float("nan")
    e = e[:n]
    t = t[:n]
    sky = None if sky_ap is None else np.asarray(sky_ap, dtype=np.float64).ravel()[:n]
    gal = None if gal_truth is None else np.asarray(gal_truth, dtype=np.float64).ravel()[:n]
    mask = continuum_mask(
        n=n,
        sky_ap=sky,
        gal_truth=gal,
        sky_line_peaks=sky_line_peaks,
    )
    r = (e - t)[mask]
    if r.size < 3:
        return float("nan")
    dr = np.diff(r)
    if dr.size < 1:
        return float("nan")
    raw = float(np.mean(dr * dr))
    scale = _hf_diff_noise_scale(r, dr)
    hf = raw / scale
    if not np.isfinite(hf):
        return float("nan")
    return float(min(hf, HF_ROUGHNESS_CAP))


def bg_band_width_penalty(
    b_sample: list[float],
    *,
    min_band_px: float = DEFAULT_MIN_BAND_PX,
) -> tuple[float, float, float]:
    """
    Optional hard floor on ``b1-b0`` and ``b3-b2`` (squared shortfall below ``min_band_px``).

    Does not penalize wide bands. With default ``min_band_px=1`` (projection floor), 1 px
    bands incur zero penalty. Returns ``(penalty, band_lo_px, band_hi_px)``.
    """
    if len(b_sample) != 4:
        return float("nan"), float("nan"), float("nan")
    b0, b1, b2, b3 = (float(x) for x in b_sample)
    band_lo = float(b1 - b0)
    band_hi = float(b3 - b2)
    floor = float(min_band_px)
    pen = 0.0
    if band_lo < floor:
        pen += (floor - band_lo) ** 2
    if band_hi < floor:
        pen += (floor - band_hi) ** 2
    return float(pen), band_lo, band_hi
