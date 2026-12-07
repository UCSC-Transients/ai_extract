"""``b_sample`` ordering vs aperture edges (ap_low / ap_high only — not center)."""
from __future__ import annotations

# Strict gaps (>1 px): band width and aperture-to-background separation.
BG_BAND_GAP_PX = 1.001
BG_APERTURE_GAP_PX = 1.001


def aperture_edges(width_px: float) -> tuple[float, float]:
    """``ap_low``, ``ap_high`` edge offsets (negative below / positive above center)."""
    half_w = 0.5 * float(width_px)
    return -half_w, half_w


def asymmetric_aperture_edges(ap_low_px: float, ap_high_px: float) -> tuple[float, float]:
    """Edge offsets for ``b_sample`` constraints: ``(-ap_low_px, +ap_high_px)``."""
    return -float(ap_low_px), float(ap_high_px)


def project_bg_sample(
    width_px: float,
    b: list[float],
    *,
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
) -> list[float]:
    """
    Enforce (strict inequalities via ``+ BG_*_GAP_PX``):

    - b[0] < b[1] - 1
    - b[1] < ap_low - 1
    - b[2] > ap_high + 1
    - b[3] > b[2] + 1

    Pass ``ap_low_px`` / ``ap_high_px`` (positive distances) for asymmetric apertures.
    """
    b = [float(x) for x in b]
    if ap_low_px is not None and ap_high_px is not None:
        ap_low, ap_high = asymmetric_aperture_edges(ap_low_px, ap_high_px)
    else:
        ap_low, ap_high = aperture_edges(width_px)
    b[1] = min(b[1], ap_low - BG_APERTURE_GAP_PX)
    b[2] = max(b[2], ap_high + BG_APERTURE_GAP_PX)
    b[0] = min(b[0], b[1] - BG_BAND_GAP_PX)
    b[3] = max(b[3], b[2] + BG_BAND_GAP_PX)
    return b
