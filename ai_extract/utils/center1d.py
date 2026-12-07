"""
IRAF-style 1D emission centering (``center1d`` in apextract / aptrace).

Reference: https://github.com/iraf-community/iraf/blob/main/noao/twodspec/apextract/aptrace.x

``ap_ctrace`` calls ``center1d(pos, profile, n, cwidth, EMISSION, cradius, threshold)``.
"""
from __future__ import annotations

import numpy as np

EMISSION = 1
ABSORPTION = 2


def center1d(
    expected_pos: float,
    profile: np.ndarray,
    cwidth: float,
    *,
    radius: float | None = None,
    threshold: float = 0.0,
    emission: bool = True,
) -> tuple[float | None, float | None]:
    """
    Center on a 1D emission (or absorption) feature.

    Parameters
    ----------
    expected_pos
        Initial y position in **0-indexed** profile coordinates.
    profile
        1D flux vector (already column-summed in the local spatial window).
    cwidth
        IRAF ``t_width`` — centroid window width (pixels).
    radius
        IRAF ``radius`` — search radius around ``expected_pos`` (default ``max(cwidth, 10)``).
    threshold
        IRAF ``threshold`` — peak-to-background range in the search region must exceed this.
    """
    prof = np.asarray(profile, dtype=np.float64).ravel()
    ny = prof.size
    if ny < 3 or not np.isfinite(expected_pos):
        return None, None

    rad = float(radius if radius is not None else max(float(cwidth), 10.0))
    half_w = max(0.5, float(cwidth) / 2.0)

    i0 = max(0, int(np.floor(expected_pos - rad)))
    i1 = min(ny, int(np.ceil(expected_pos + rad)) + 1)
    if i1 - i0 < 3:
        return None, None

    seg = prof[i0:i1]
    y_seg = np.arange(i0, i1, dtype=np.float64)
    peak_range = float(np.max(seg) - np.min(seg))
    if peak_range < float(threshold):
        return None, None

    if emission:
        imax = int(np.argmax(seg))
        peak_y = float(y_seg[imax])
        peak_val = float(seg[imax])
        bg = float(np.median(prof))
    else:
        imin = int(np.argmin(seg))
        peak_y = float(y_seg[imin])
        peak_val = float(-seg[imin])
        bg = float(np.median(prof))

    c0 = max(0, int(np.floor(peak_y - half_w)))
    c1 = min(ny, int(np.ceil(peak_y + half_w)) + 1)
    if c1 - c0 < 2:
        sn = peak_val - bg
        return peak_y, sn if sn > 0 else None

    win = prof[c0:c1] - bg
    y_win = np.arange(c0, c1, dtype=np.float64)
    if emission:
        flux = np.maximum(win, 0.0)
    else:
        flux = np.maximum(-win, 0.0)
    total = float(flux.sum())
    if total <= 0:
        return None, None
    center = float(np.sum(y_win * flux) / total)
    sn = float((peak_val - bg) / (np.std(prof) + 1e-6))
    return center, sn
