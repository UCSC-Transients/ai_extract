"""Classical spatial-profile center (no SN/galaxy position priors)."""
from __future__ import annotations

import numpy as np

from ai_extract.utils.profile_analysis import find_best_trace_classical


def classical_center_y(
    image_2d: np.ndarray,
    *,
    chip_center: float | None = None,
) -> float | None:
    """
    Parameters
    ----------
    image_2d : (ny, nx) spectrogram, any arm (raw or normalized).
    Returns
    -------
    float or None
        Best-scoring peak center in pixel y, or None if finder fails.
    """
    if image_2d.ndim != 2:
        raise ValueError(f"expected 2D image, got {image_2d.shape}")
    ny = image_2d.shape[0]
    if chip_center is None:
        chip_center = ny / 2.0
    fit = find_best_trace_classical(image_2d.astype(np.float64), chip_center=chip_center)
    if fit is None:
        return None
    return float(fit["center"])
