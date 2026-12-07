"""Cheap peak morphology on 1D profiles (image-derived only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks



@dataclass
class PeakMeasurement:
    y_px: float
    y_norm: float
    prominence: float
    scipy_width: float
    fwhm_pix: float
    sharpness: float
    valley_depth: float
    local_snr: float
    rel_brightness: float
    arm_id: int


def residual_profile(profile: np.ndarray) -> tuple[np.ndarray, float]:
    """Coarse global continuum for peak finding only."""
    continuum = float(np.percentile(profile, 20))
    residual = profile - continuum
    noise = float(np.median(np.abs(residual - np.median(residual))) * 1.48)
    return residual, max(noise, 1e-6)


def _smooth_profile(profile: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    if sigma <= 0:
        return profile.astype(np.float64)
    return gaussian_filter1d(profile.astype(np.float64), sigma=sigma, mode="nearest")


def feature_bounds_second_deriv(
    profile: np.ndarray,
    peak_idx: int,
    *,
    y_lo: int = 0,
    y_hi: int | None = None,
    smooth_sigma: float = 1.5,
    min_half_width: int = 2,
) -> tuple[int, int]:
    """
    Estimate feature [lo, hi] from inflection points of a smoothed profile (d2 zero crossings).

    On the left wing, profile is convex (d2 > 0) below the peak; at the peak top d2 < 0.
    Outermost crossing d2: + -> - marks transition from background rise into the feature.
    """
    n = len(profile)
    y_hi = n - 1 if y_hi is None else min(y_hi, n - 1)
    y_lo = max(0, min(y_lo, n - 1))
    peak_idx = int(np.clip(peak_idx, y_lo, y_hi))

    smooth = _smooth_profile(profile, smooth_sigma)
    d2 = np.gradient(np.gradient(smooth))

    lo = y_lo
    for i in range(peak_idx - 1, y_lo, -1):
        if d2[i] >= 0.0 and d2[i + 1] < 0.0:
            lo = i
            break

    hi = y_hi
    for i in range(peak_idx + 1, y_hi + 1):
        if d2[i] >= 0.0 and d2[i - 1] < 0.0:
            hi = i
            break

    if hi - lo < min_half_width:
        lo = max(y_lo, peak_idx - min_half_width)
        hi = min(y_hi, peak_idx + min_half_width)
    return lo, hi


def local_background_profile(
    profile: np.ndarray,
    peak_idx: int,
    lo: int,
    hi: int,
) -> np.ndarray:
    """
    Linear local baseline between wing anchors (lo, hi); subtract from profile.

    Wide features get wide anchors; narrow features on a host slope get a sloped
    baseline between the SN wing and the inter-peak valley.
    """
    n = len(profile)
    lo = int(np.clip(lo, 0, n - 1))
    hi = int(np.clip(hi, 0, n - 1))
    if lo == hi:
        return profile - float(profile[lo])
    idx = np.arange(n, dtype=np.float64)
    baseline = np.interp(idx, [float(lo), float(hi)], [float(profile[lo]), float(profile[hi])])
    return profile.astype(np.float64) - baseline


def refine_bounds_with_peaks(
    profile: np.ndarray,
    peak_idx: int,
    lo: int,
    hi: int,
    all_peaks: np.ndarray,
) -> tuple[int, int]:
    """Shrink integration window so adjacent peaks do not share the same wing."""
    n = len(profile)
    others = [int(p) for p in all_peaks if int(p) != int(peak_idx)]
    for op in sorted(others, key=lambda p: abs(p - peak_idx)):
        if op < peak_idx:
            valley = int(np.argmin(profile[op : peak_idx + 1])) if peak_idx > op else op
            lo = max(lo, min(valley, peak_idx - 1))
        elif op > peak_idx:
            valley = int(np.argmin(profile[peak_idx : op + 1])) if op > peak_idx else op
            hi = min(hi, max(valley, peak_idx + 1))
    if lo >= peak_idx:
        lo = max(0, peak_idx - 2)
    if hi <= peak_idx:
        hi = min(n - 1, peak_idx + 2)
    return lo, hi


def fwhm_pixels_local(
    profile: np.ndarray,
    peak_idx: int,
    *,
    all_peaks: np.ndarray | None = None,
    y_lo: int = 0,
    y_hi: int | None = None,
    half_frac: float = 0.5,
) -> tuple[float, int, int]:
    """
    FWHM after local background subtraction and d2-based feature bounds.

    Returns (fwhm, lo, hi).
    """
    n = len(profile)
    y_hi = n - 1 if y_hi is None else min(y_hi, n - 1)
    peak_idx = int(np.clip(peak_idx, 0, n - 1))
    lo, hi = feature_bounds_second_deriv(profile, peak_idx, y_lo=y_lo, y_hi=y_hi)
    if all_peaks is not None and len(all_peaks) > 0:
        lo, hi = refine_bounds_with_peaks(profile, peak_idx, lo, hi, all_peaks)
    local = local_background_profile(profile, peak_idx, lo, hi)
    local = np.maximum(local, 0.0)
    peak_val = float(local[peak_idx])
    if peak_val <= 0:
        return 1.0, lo, hi
    thresh = peak_val * half_frac
    li, ri = peak_idx, peak_idx
    while li > lo and local[li] >= thresh:
        li -= 1
    while ri < hi and local[ri] >= thresh:
        ri += 1
    return float(max(ri - li, 1)), lo, hi


def fwhm_pixels(residual: np.ndarray, peak_idx: int, half_frac: float = 0.5) -> float:
    """Legacy global-residual FWHM (avoid for paired morphology)."""
    n = len(residual)
    if peak_idx < 0 or peak_idx >= n:
        return 1.0
    peak_val = float(residual[peak_idx])
    if peak_val <= 0:
        return 1.0
    thresh = peak_val * half_frac
    lo, hi = peak_idx, peak_idx
    while lo > 0 and residual[lo] >= thresh:
        lo -= 1
    while hi < n - 1 and residual[hi] >= thresh:
        hi += 1
    return float(max(hi - lo, 1))


def local_prominence_at_peak(
    profile: np.ndarray,
    peak_idx: int,
    *,
    all_peaks: np.ndarray | None = None,
    y_lo: int = 0,
    y_hi: int | None = None,
) -> float:
    lo, hi = feature_bounds_second_deriv(profile, peak_idx, y_lo=y_lo, y_hi=y_hi)
    if all_peaks is not None and len(all_peaks) > 0:
        lo, hi = refine_bounds_with_peaks(profile, peak_idx, lo, hi, all_peaks)
    local = local_background_profile(profile, peak_idx, lo, hi)
    left = local[lo:peak_idx] if lo < peak_idx else np.array([])
    right = local[peak_idx + 1 : hi + 1] if peak_idx < hi else np.array([])
    wing = 0.0
    if left.size:
        wing = max(wing, float(np.max(left)))
    if right.size:
        wing = max(wing, float(np.max(right)))
    return float(max(local[peak_idx] - wing, 0.0))


def valley_depth_between_peaks(profile: np.ndarray, peak_idx: int, all_peaks: np.ndarray) -> float:
    if len(all_peaks) <= 1:
        return 0.0
    others = all_peaks[all_peaks != peak_idx]
    if len(others) == 0:
        return 0.0
    nearest = int(others[np.argmin(np.abs(others - peak_idx))])
    lo, hi = sorted((peak_idx, nearest))
    if hi <= lo + 1:
        return 0.0
    local_lo, _ = feature_bounds_second_deriv(profile, peak_idx, y_lo=lo, y_hi=hi)
    local_hi, _ = feature_bounds_second_deriv(profile, nearest, y_lo=lo, y_hi=hi)
    lo_b, hi_b = min(local_lo, local_hi), max(local_lo, local_hi)
    segment = profile[lo_b : hi_b + 1]
    peak_val = float(profile[peak_idx])
    return float(max(peak_val - float(np.min(segment)), 0.0))


def measure_peak(
    profile: np.ndarray,
    peak_idx: int,
    *,
    prom: float,
    scipy_w: float,
    all_peaks: np.ndarray,
    arm_id: int,
    y_lo: int | None = None,
    y_hi: int | None = None,
) -> PeakMeasurement:
    from ai_extract.training.stage1_bounds import CHIP_Y_FULL_HI, CHIP_Y_FULL_LO

    if y_lo is None:
        y_lo = CHIP_Y_FULL_LO
    if y_hi is None:
        y_hi = CHIP_Y_FULL_HI
    ny = len(profile)
    denom = float(max(ny - 1, 1))
    _, noise = residual_profile(profile)
    fwhm, _, _ = fwhm_pixels_local(
        profile, int(peak_idx), all_peaks=all_peaks, y_lo=y_lo, y_hi=y_hi
    )
    local_prom = local_prominence_at_peak(
        profile, int(peak_idx), all_peaks=all_peaks, y_lo=y_lo, y_hi=y_hi
    )
    valley = valley_depth_between_peaks(profile, int(peak_idx), all_peaks)
    sl = profile[y_lo : y_hi + 1].astype(np.float64)
    med_sl = float(np.median(sl)) if len(sl) else 0.0
    rel_b = float(profile[peak_idx]) / max(med_sl, 1e-6)
    prom_use = max(local_prom, float(prom))
    return PeakMeasurement(
        y_px=float(peak_idx),
        y_norm=float(peak_idx) / denom,
        prominence=prom_use,
        scipy_width=float(scipy_w),
        fwhm_pix=fwhm,
        sharpness=prom_use / max(fwhm, 0.5),
        valley_depth=valley,
        local_snr=prom_use / noise,
        rel_brightness=rel_b,
        arm_id=arm_id,
    )


def prominence_at_y(
    profile: np.ndarray, y_px: float, *, y_lo: int | None = None, y_hi: int | None = None
) -> tuple[float, float]:
    from ai_extract.training.stage1_bounds import CHIP_Y_FULL_HI, CHIP_Y_FULL_LO

    if y_lo is None:
        y_lo = CHIP_Y_FULL_LO
    if y_hi is None:
        y_hi = CHIP_Y_FULL_HI
    yi = int(np.clip(round(y_px), 0, len(profile) - 1))
    prom = local_prominence_at_peak(profile, yi, y_lo=y_lo, y_hi=y_hi)
    fwhm, _, _ = fwhm_pixels_local(profile, yi, y_lo=y_lo, y_hi=y_hi)
    return prom, fwhm


def morphology_score_at_y(prof_blue: np.ndarray, prof_red: np.ndarray, y: float) -> float:
    pb, fwhm_b = prominence_at_y(prof_blue, y)
    pr, fwhm_r = prominence_at_y(prof_red, y)
    narrow = 1.0 / max(0.5 * (fwhm_b + fwhm_r), 0.5)
    return (pb + pr) * narrow


def _merge_peak_indices(indices: list[int], *, min_sep: int = 3) -> np.ndarray:
    if not indices:
        return np.array([], dtype=int)
    uniq = sorted({int(i) for i in indices})
    merged: list[int] = []
    for idx in uniq:
        if merged and abs(idx - merged[-1]) < min_sep:
            continue
        merged.append(idx)
    return np.array(merged, dtype=int)


def _detrend_search_band(profile: np.ndarray) -> np.ndarray:
    """Linear detrend inside classical search band to expose shoulders on host slopes."""
    from ai_extract.training.stage1_bounds import SEARCH_Y_HI, SEARCH_Y_LO

    y0, y1 = int(SEARCH_Y_LO), int(SEARCH_Y_HI)
    seg = profile[y0 : y1 + 1].astype(np.float64)
    if seg.size < 4:
        return profile.astype(np.float64)
    x = np.arange(seg.size, dtype=np.float64)
    coeff = np.polyfit(x, seg, 1)
    trend = np.polyval(coeff, x)
    out = profile.astype(np.float64).copy()
    out[y0 : y1 + 1] = seg - trend + float(np.median(seg))
    return out


def find_peaks_with_morphology(
    profile: np.ndarray,
    *,
    arm_id: int = 0,
    k: int = 4,
    y_lo: int | None = None,
    y_hi: int | None = None,
    prominence_mult: float = 3.0,
) -> list[PeakMeasurement]:
    from ai_extract.training.stage1_bounds import CHIP_Y_FULL_HI, CHIP_Y_FULL_LO

    if y_lo is None:
        y_lo = CHIP_Y_FULL_LO
    if y_hi is None:
        y_hi = CHIP_Y_FULL_HI
    residual, noise = residual_profile(profile)
    y_lo_i, y_hi_i = int(y_lo), int(y_hi)
    band = residual[y_lo_i : y_hi_i + 1]
    peaks, props = find_peaks(band, prominence=prominence_mult * noise, width=1.0)
    if len(peaks) == 0:
        if band.size:
            peaks = np.array([int(np.argmax(band)) + y_lo_i])
            props = {"prominences": np.array([float(band[peaks[0] - y_lo_i])]), "widths": np.array([1.0])}
        else:
            peaks = np.array([len(profile) // 2])
            props = {"prominences": np.array([0.0]), "widths": np.array([1.0])}
    else:
        peaks = peaks + y_lo_i

    order = np.argsort(-props.get("prominences", np.zeros(len(peaks))))
    peaks = peaks[order[:k]]
    prom = props.get("prominences", np.ones(len(peaks)))[order[:k]]
    widths = props.get("widths", np.ones(len(peaks)))[order[:k]]

    out: list[PeakMeasurement] = []
    for i, p in enumerate(peaks):
        out.append(
            measure_peak(
                profile,
                int(p),
                prom=float(prom[i]) if i < len(prom) else 0.0,
                scipy_w=float(widths[i]) if i < len(widths) else 1.0,
                all_peaks=peaks,
                arm_id=arm_id,
                y_lo=y_lo,
                y_hi=y_hi,
            )
        )
    return out


def find_peaks_host_aware(
    profile: np.ndarray,
    *,
    arm_id: int = 0,
    k: int = 6,
    y_lo: int | None = None,
    y_hi: int | None = None,
) -> list[PeakMeasurement]:
    from ai_extract.training.stage1_bounds import CHIP_Y_FULL_HI, CHIP_Y_FULL_LO

    if y_lo is None:
        y_lo = CHIP_Y_FULL_LO
    if y_hi is None:
        y_hi = CHIP_Y_FULL_HI
    """
    Standard residual peaks plus trace-band peaks on the canonical trace profile.

    Finds SN shoulders on bright galaxy hosts that standard prominence misses.
    """
    detrended = _detrend_search_band(profile)
    primary = find_peaks_with_morphology(
        detrended, arm_id=arm_id, k=k, y_lo=y_lo, y_hi=y_hi, prominence_mult=2.5
    )
    idx_primary = [int(round(p.y_px)) for p in primary]

    from ai_extract.utils.flat_profile import search_band_peak_indices

    idx_sensitive = search_band_peak_indices(detrended)

    merged = _merge_peak_indices(idx_primary + idx_sensitive, min_sep=3)
    if merged.size == 0:
        return primary

    residual, _ = residual_profile(profile)
    order = np.argsort([-float(residual[int(pi)]) for pi in merged])
    merged = merged[order[:k]]

    out: list[PeakMeasurement] = []
    for pi in merged:
        out.append(
            measure_peak(
                profile,
                int(pi),
                prom=float(residual[int(pi)]),
                scipy_w=1.0,
                all_peaks=merged,
                arm_id=arm_id,
                y_lo=y_lo,
                y_hi=y_hi,
            )
        )
    return out
