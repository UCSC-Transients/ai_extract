"""Sky-line metrics on extracted SN spectrum residuals (arm-specific wavelength grid)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

# Default dual-beam wavelength ranges (match batch_generate_spectra.py).
BLUE_WAVE_START = 3500.0
BLUE_WAVE_END = 5550.0
RED_WAVE_START = 5500.0
RED_WAVE_END = 9400.0


def _local_peaks(smoothed: np.ndarray, *, min_prominence_frac: float = 0.08) -> list[int]:
    spec = np.asarray(smoothed, dtype=np.float64).ravel()
    if spec.size < 5:
        return []
    med = float(np.median(spec))
    amp = float(np.max(spec) - med)
    if amp <= 0:
        return []
    thresh = med + min_prominence_frac * amp
    peaks: list[int] = []
    for i in range(1, spec.size - 1):
        if spec[i] >= thresh and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]:
            if not peaks or i - peaks[-1] > 3:
                peaks.append(i)
    return peaks


@lru_cache(maxsize=16)
def sky_line_peak_indices(
    nx: int,
    sky_spectrum_path: str,
    wave_start: float,
    wave_end: float,
) -> tuple[int, ...]:
    """Peak dispersion-pixel indices for this arm's wavelength span."""
    path = Path(sky_spectrum_path)
    if not path.is_file():
        return tuple()
    data = np.loadtxt(path)
    wave, flux = data[:, 0], data[:, 1]
    x = np.linspace(float(wave_start), float(wave_end), int(nx))
    spec = np.interp(x, wave, flux)
    sm = gaussian_filter1d(spec, sigma=1.0)
    return tuple(_local_peaks(sm))


def sky_line_peak_indices_blue(nx: int, sky_spectrum_path: str) -> tuple[int, ...]:
    return sky_line_peak_indices(nx, sky_spectrum_path, BLUE_WAVE_START, BLUE_WAVE_END)


def sky_line_peak_indices_red(nx: int, sky_spectrum_path: str) -> tuple[int, ...]:
    return sky_line_peak_indices(nx, sky_spectrum_path, RED_WAVE_START, RED_WAVE_END)


def save_sky_line_peaks_json(path: str, nx: int, peaks: tuple[int, ...]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"nx": int(nx), "peaks": list(peaks)}, f, indent=2)


def sky_line_dipole_mse(
    extracted: np.ndarray,
    truth: np.ndarray,
    peak_indices: tuple[int, ...] | list[int],
) -> float:
    """
    Legacy dipole penalty (superseded by ``sky_line_rms_ratio`` for Stage 4 training).
    """
    e = np.asarray(extracted, dtype=np.float64).ravel()
    t = np.asarray(truth, dtype=np.float64).ravel()
    n = min(e.size, t.size)
    if n < 3 or not peak_indices:
        return float("nan")
    errs: list[float] = []
    for p in peak_indices:
        pi = int(p)
        if 1 <= pi < n - 1:
            r_m = float(e[pi - 1] - t[pi - 1])
            r_p = float(e[pi + 1] - t[pi + 1])
            d = r_m + r_p
            errs.append(d * d)
    return float(np.mean(errs)) if errs else float("nan")


def sky_line_rms_ratio(
    extracted: np.ndarray,
    truth: np.ndarray,
    peak_indices: tuple[int, ...] | list[int],
    *,
    line_half_width: int = 1,
    near_inner: int = 3,
    near_outer: int = 8,
) -> tuple[float, float, float]:
    """
    RMS(extracted−truth) on strong sky-line pixels divided by RMS on nearby off-line pixels.

    Returns ``(ratio, rms_on, rms_off)``. Ideal ``ratio`` is 1.0 (line artifacts match baseline).
    """
    e = np.asarray(extracted, dtype=np.float64).ravel()
    t = np.asarray(truth, dtype=np.float64).ravel()
    n = min(e.size, t.size)
    if n < 3 or not peak_indices:
        return float("nan"), float("nan"), float("nan")
    res = e[:n] - t[:n]
    on_idx: set[int] = set()
    near_idx: set[int] = set()
    lw = max(0, int(line_half_width))
    ni = max(lw + 1, int(near_inner))
    no = max(ni, int(near_outer))
    for p in peak_indices:
        pi = int(p)
        for d in range(-lw, lw + 1):
            j = pi + d
            if 0 <= j < n:
                on_idx.add(j)
        for d in range(ni, no + 1):
            for j in (pi - d, pi + d):
                if 0 <= j < n and j not in on_idx:
                    near_idx.add(j)
    if not on_idx or not near_idx:
        return float("nan"), float("nan"), float("nan")
    rms_on = float(np.sqrt(np.mean(res[list(on_idx)] ** 2)))
    rms_off = float(np.sqrt(np.mean(res[list(near_idx)] ** 2)))
    if rms_off <= 0.0:
        if rms_on <= 0.0:
            return 1.0, rms_on, rms_off
        return float("nan"), rms_on, rms_off
    ratio = rms_on / rms_off
    return ratio, rms_on, rms_off


def sky_line_rms_ratio_loss(
    extracted: np.ndarray,
    truth: np.ndarray,
    peak_indices: tuple[int, ...] | list[int],
    *,
    line_half_width: int = 1,
    near_inner: int = 3,
    near_outer: int = 8,
) -> tuple[float, float]:
    """Training penalty ``(ratio − 1)²``; also returns the ratio (ideal 1)."""
    ratio, _, _ = sky_line_rms_ratio(
        extracted,
        truth,
        peak_indices,
        line_half_width=line_half_width,
        near_inner=near_inner,
        near_outer=near_outer,
    )
    if not np.isfinite(ratio):
        return float("nan"), float("nan")
    loss = float((ratio - 1.0) ** 2)
    return loss, ratio
