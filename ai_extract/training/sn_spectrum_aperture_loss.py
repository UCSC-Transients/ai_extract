"""Stage 5 SN spectrum loss: MAD-normalized block shape + log flux ratio vs fixed truth."""
from __future__ import annotations

import math

import numpy as np

from ai_extract.training.galaxy_aperture_shape_loss import (
    DEFAULT_BLOCK_BIAS_PX,
    DEFAULT_SKY_DOM_K,
    _block_means,
    _noise_block_scale,
)

MIN_SN_AMP_COUNTS = 1e-6
MEDIAN_FLOOR = 1e-6
DEFAULT_HUBER_DELTA_SIGMA = 3.0


def _mean_finite(*values: float) -> float:
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


def sn_spectrum_continuum_mask(
    *,
    n: int,
    sn_truth: np.ndarray,
    gal_ap_truth: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
    line_half_width: int = 1,
) -> np.ndarray:
    """Use the full wavelength range; truth-host intensity never hides difficult bins."""
    return np.isfinite(np.asarray(sn_truth).ravel()[:int(n)])


def _robust_normalize_masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    xm = np.asarray(x, dtype=np.float64).ravel()[mask]
    if xm.size < 3:
        return np.asarray(x, dtype=np.float64).ravel()
    med = float(np.nanmedian(xm))
    mad = float(np.nanmedian(np.abs(xm - med))) + 1e-6
    return (np.asarray(x, dtype=np.float64).ravel() - med) / mad


def _huber_clip_residual(residual: np.ndarray, *, delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA) -> np.ndarray:
    r = np.asarray(residual, dtype=np.float64).ravel()
    if r.size < 3:
        return r
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    sigma = max(mad * 1.4826, 1e-6)
    delta = max(float(delta_sigma) * sigma, 1e-6)
    return np.clip(r, -delta, delta)


def sn_spectrum_shape_loss(
    extracted: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    *,
    block_px: int = DEFAULT_BLOCK_BIAS_PX,
    robust_shape: bool = False,
    huber_delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA,
) -> float:
    """``p75(|block_mean(ext_n - truth_n)|) / noise_scale`` on continuum mask."""
    ext = np.asarray(extracted, dtype=np.float64).ravel()
    tr = np.asarray(truth, dtype=np.float64).ravel()
    m = np.asarray(mask, dtype=bool).ravel()
    n = min(ext.size, tr.size, m.size)
    if n < max(3, int(block_px)):
        return float("nan")
    ext, tr, m = ext[:n], tr[:n], m[:n]
    if m.sum() < max(3, int(block_px)):
        m = np.ones(n, dtype=bool)
    if not np.isfinite(ext[m]).all() or not np.isfinite(tr[m]).all():
        return float("inf")
    # One multiplicative normalization only: no fitted offset or independent arm correction.
    denom = float(np.dot(tr[m], tr[m]))
    if denom <= 0:
        return float("inf")
    scale = float(np.dot(ext[m], tr[m]) / denom)
    if scale <= 0:
        return float(1.0 + np.mean((ext[m]-tr[m])**2) / (denom / m.sum()))
    residual = (ext[m] / scale - tr[m]) / max(float(np.mean(np.abs(tr[m]))), 1e-6)
    # Retain all wavelength bins and amplitude-independent shape distortion.
    if robust_shape:
        delta = max(float(huber_delta_sigma) * 0.01, 1e-6)
        a = np.abs(residual)
        return float(np.mean(np.where(a <= delta, residual**2, 2*delta*a-delta**2)))
    return float(np.mean(residual**2))


def sn_spectrum_flux_loss(
    extracted: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float, bool]:
    """
    ``(log(m_ext/m_truth))^2`` and flux ratio on the full continuum mask.

    Returns ``(L_flux, flux_ratio, flux_skipped)``. When the continuum median of
    the extracted spectrum is non-positive (background oversubtraction), flux is
    skipped (``nan`` losses) — Stage 5 does not optimize these; Stage 6 bg work
    should address them.
    """
    ext = np.asarray(extracted, dtype=np.float64).ravel()
    tr = np.asarray(truth, dtype=np.float64).ravel()
    m = np.asarray(mask, dtype=bool).ravel()
    n = min(ext.size, tr.size, m.size)
    if n < 3:
        return float("nan"), float("nan"), True
    ext, tr, m = ext[:n], tr[:n], m[:n]
    if m.sum() < 3:
        m = np.ones(n, dtype=bool)
    m_ext = float(np.nanmedian(ext[m]))
    m_truth = float(np.nanmedian(tr[m]))
    if m_truth <= MEDIAN_FLOOR:
        return float("nan"), float("nan"), True
    if not math.isfinite(m_ext):
        return float("inf"), float("nan"), True
    ratio = m_ext / m_truth
    if not math.isfinite(ratio):
        return float("nan"), float("nan"), True
    return float((ratio - 1.0)**2), float(ratio), False


def sn_spectrum_arm_metrics(
    extracted: np.ndarray,
    truth: np.ndarray,
    *,
    gal_ap_truth: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    block_px: int = DEFAULT_BLOCK_BIAS_PX,
    shape_weight: float = 1.0,
    flux_weight: float = 0.25,
    robust_shape: bool = False,
    huber_delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA,
) -> dict[str, float]:
    n = min(
        np.asarray(extracted, dtype=np.float64).size,
        np.asarray(truth, dtype=np.float64).size,
    )
    mask = sn_spectrum_continuum_mask(
        n=n,
        sn_truth=truth,
        gal_ap_truth=gal_ap_truth,
        sky_line_peaks=sky_line_peaks,
    )
    l_shape = sn_spectrum_shape_loss(
        extracted,
        truth,
        mask,
        block_px=block_px,
        robust_shape=robust_shape,
        huber_delta_sigma=huber_delta_sigma,
    )
    l_flux, flux_ratio, flux_skipped = sn_spectrum_flux_loss(extracted, truth, mask)
    total = float("nan")
    if math.isfinite(l_shape):
        total = shape_weight * l_shape
        if math.isfinite(l_flux):
            total += flux_weight * l_flux
    elif math.isfinite(l_flux):
        total = flux_weight * l_flux
    fr = float(flux_ratio) if math.isfinite(flux_ratio) else float("nan")
    return {
        "L_shape": float(l_shape),
        "L_flux": float(l_flux),
        "flux_ratio": fr,
        "flux_skipped": bool(flux_skipped),
        "L_total": float(total),
        "n_mask": float(mask.sum()),
    }


def sn_spectrum_pair_loss(
    *,
    blue_ext: np.ndarray,
    red_ext: np.ndarray,
    blue_truth: np.ndarray,
    red_truth: np.ndarray,
    peaks_blue: tuple[int, ...] | list[int] | None = None,
    peaks_red: tuple[int, ...] | list[int] | None = None,
    gal_ap_blue: np.ndarray | None = None,
    gal_ap_red: np.ndarray | None = None,
    shape_weight: float = 1.0,
    flux_weight: float = 0.25,
    block_px: int = DEFAULT_BLOCK_BIAS_PX,
    robust_shape: bool = False,
    huber_delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA,
) -> dict[str, float]:
    mb = sn_spectrum_arm_metrics(
        blue_ext,
        blue_truth,
        gal_ap_truth=gal_ap_blue,
        sky_line_peaks=peaks_blue,
        block_px=block_px,
        shape_weight=shape_weight,
        flux_weight=flux_weight,
        robust_shape=robust_shape,
        huber_delta_sigma=huber_delta_sigma,
    )
    mr = sn_spectrum_arm_metrics(
        red_ext,
        red_truth,
        gal_ap_truth=gal_ap_red,
        sky_line_peaks=peaks_red,
        block_px=block_px,
        shape_weight=shape_weight,
        flux_weight=flux_weight,
        robust_shape=robust_shape,
        huber_delta_sigma=huber_delta_sigma,
    )
    combined = sn_spectrum_arm_metrics(np.concatenate((blue_ext, red_ext)),
        np.concatenate((blue_truth, red_truth)), shape_weight=shape_weight, flux_weight=flux_weight,
        block_px=block_px, robust_shape=robust_shape, huber_delta_sigma=huber_delta_sigma)
    l_total = combined["L_total"]
    flux_skip = combined["flux_skipped"]
    flux_ratio = combined["flux_ratio"]
    l_flux = combined["L_flux"]
    return {
        "L_shape": combined["L_shape"],
        "L_flux": l_flux,
        "flux_ratio": flux_ratio,
        "L_total": l_total,
        "flux_skipped": flux_skip,
        "flux_skipped_blue": bool(mb.get("flux_skipped")),
        "flux_skipped_red": bool(mr.get("flux_skipped")),
        "L_shape_blue": mb["L_shape"],
        "L_shape_red": mr["L_shape"],
        "L_flux_blue": mb["L_flux"],
        "L_flux_red": mr["L_flux"],
        "flux_ratio_blue": mb["flux_ratio"],
        "flux_ratio_red": mr["flux_ratio"],
    }


def stage5_skip_sample(metrics: dict) -> bool:
    """Skip Stage 5 training when flux is unusable (oversubtracted bg on either arm)."""
    return bool(metrics.get("flux_skipped"))
