"""Classical spatial-profile peak finding (ported from gemini_extract)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, percentile_filter
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from ai_extract.utils.flat_profile import (
    column_sky_subtract,
    flat_science_image,
    get_collapsed_profile,
    pick_search_band_y,
    search_band_peak_indices,
)

__all__ = [
    "get_collapsed_profile",
    "pick_search_band_y",
    "search_band_peak_indices",
    "fit_gaussian_simple",
    "find_best_trace_classical",
]


def fit_gaussian_simple(x: np.ndarray, y: np.ndarray, center_guess: float):
    idx = np.abs(x - center_guess) < 10
    if np.sum(idx) < 5:
        return None
    x_sub = x[idx]
    y_sub = y[idx]

    def model(xv, a, mu, sig, c):
        return a * np.exp(-0.5 * ((xv - mu) / sig) ** 2) + c

    bg = np.min(y_sub)
    amp = np.max(y_sub) - bg
    p0 = [amp, center_guess, 2.0, bg]
    try:
        popt, _ = curve_fit(model, x_sub, y_sub, p0=p0, maxfev=1000)
        return {
            "amp": popt[0],
            "center": popt[1],
            "sigma": abs(popt[2]),
            "fwhm": abs(popt[2]) * 2.355,
            "score": popt[0],
        }
    except Exception:
        return None


def find_best_trace_classical(image: np.ndarray, chip_center: float | None = None):
    """
    Multi-peak morphological finder; scores candidates — does not assume brightest = SN.
    """
    profile = get_collapsed_profile(image)
    x = np.arange(len(profile))
    continuum = percentile_filter(profile, percentile=20, size=40)
    continuum = gaussian_filter(continuum, sigma=5)
    residual = profile - continuum
    noise = np.median(np.abs(residual - np.median(residual))) * 1.48
    if noise == 0:
        noise = 1.0
    peaks, _props = find_peaks(residual, prominence=3.0 * noise, width=1.0)
    if len(peaks) == 0:
        center_slice = slice(int(len(profile) * 0.33), int(len(profile) * 0.66))
        sub_prof = profile[center_slice]
        if len(sub_prof) > 0:
            peaks = [int(np.argmax(sub_prof)) + center_slice.start]
        else:
            return None
    if chip_center is None:
        chip_center = len(profile) / 2.0
    candidates = []
    for p in peaks:
        fit = fit_gaussian_simple(x, residual, p)
        if fit:
            dist_penalty = np.exp(-0.5 * ((fit["center"] - chip_center) / 30.0) ** 2)
            fit["score"] = fit["amp"] * dist_penalty
            candidates.append(fit)
    if not candidates:
        return None
    return max(candidates, key=lambda c: c["score"])
