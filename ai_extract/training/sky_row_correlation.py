"""Sky-line tilt from cross-correlation of single-row extractions across the chip."""
from __future__ import annotations

import numpy as np

from ai_extract.synthetic.generate import (
    SKY_TILT_SPAN_PX_MAX,
    sky_row_lag_extent_px,
    sky_xcorr_max_lag_px,
)

DEFAULT_EDGE_MARGIN = 5


def estimate_xcorr_lag_px(
    ref: np.ndarray,
    sig: np.ndarray,
    *,
    max_lag: int,
) -> float:
    """
    Lag (pixels) that best aligns ``sig`` to ``ref`` via normalized cross-correlation.

    Positive lag means ``sig`` appears shifted right relative to ``ref`` (higher column index).
    Search is limited to ``[-max_lag, max_lag]`` to avoid spurious distant peaks.
    """
    ref = np.asarray(ref, dtype=np.float64).ravel()
    sig = np.asarray(sig, dtype=np.float64).ravel()
    n = min(ref.size, sig.size)
    if n < 16:
        return 0.0
    ref = ref[:n]
    sig = sig[:n]
    ref = ref - float(np.mean(ref))
    sig = sig - float(np.mean(sig))
    ref_std = float(np.std(ref))
    sig_std = float(np.std(sig))
    if ref_std < 1e-9 or sig_std < 1e-9:
        return 0.0
    ref = ref / ref_std
    sig = sig / sig_std
    max_lag = max(0, int(max_lag))
    best_lag = 0
    best_score = float("-inf")
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a = ref[lag:]
            b = sig[: n - lag]
        else:
            a = ref[: n + lag]
            b = sig[-lag:]
        if a.size < 8:
            continue
        score = float(np.dot(a, b) / a.size)
        if score > best_score:
            best_score = score
            best_lag = lag
    return float(-best_lag)


def skyline_row_lag_px(
    image: np.ndarray,
    *,
    row_lo: int | None = None,
    row_hi: int | None = None,
    max_lag: int | None = None,
    edge_margin: int = DEFAULT_EDGE_MARGIN,
    sky_tilt_span_px_max: float = SKY_TILT_SPAN_PX_MAX,
) -> float:
    """
    Cross-correlation lag between 1D extractions at two spatial rows (top vs bottom).

    Estimates dispersion-direction shift of sky lines across the chip (tilt).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2 or img.shape[0] < 4:
        return 0.0
    ny, _ = img.shape
    y0 = 0 if row_lo is None else int(row_lo)
    y1 = ny - 1 if row_hi is None else int(row_hi)
    y0 = int(np.clip(y0, 0, ny - 1))
    y1 = int(np.clip(y1, 0, ny - 1))
    if y0 == y1:
        return 0.0
    if max_lag is None:
        pair_extent = abs(float(sky_tilt_span_px_max)) * abs(y1 - y0) / max(ny - 1, 1)
        max_lag = max(1, int(np.ceil(pair_extent * 1.25)))
    spec_lo = img[y0, :]
    spec_hi = img[y1, :]
    return estimate_xcorr_lag_px(spec_lo, spec_hi, max_lag=max_lag)


def skyline_tilt_features_for_image(
    image: np.ndarray,
    *,
    edge_margin: int = DEFAULT_EDGE_MARGIN,
    max_lag: int | None = None,
    lag_scale_px: float | None = None,
    sky_tilt_span_px_max: float = SKY_TILT_SPAN_PX_MAX,
) -> tuple[float, float]:
    """
    Return ``(lag_px, lag_norm)`` for one 2D arm (column-skysub science).

    ``lag_norm`` is lag / lag_scale_px for network conditioning.
    """
    ny = int(image.shape[0])
    margin = max(0, int(edge_margin))
    y_lo = min(margin, ny - 1)
    y_hi = max(y_lo + 1, ny - 1 - margin)
    if max_lag is None:
        max_lag = sky_xcorr_max_lag_px(
            ny,
            edge_margin=margin,
            sky_tilt_span_px_max=sky_tilt_span_px_max,
        )
    if lag_scale_px is None:
        lag_scale_px = sky_row_lag_extent_px(
            sky_tilt_span_px_max,
            ny,
            edge_margin=margin,
        )
    lag = skyline_row_lag_px(
        image,
        row_lo=y_lo,
        row_hi=y_hi,
        max_lag=max_lag,
        edge_margin=margin,
        sky_tilt_span_px_max=sky_tilt_span_px_max,
    )
    scale = max(float(lag_scale_px), 1.0)
    return lag, float(np.clip(lag / scale, -2.0, 2.0))


def skyline_tilt_features_batch(
    images: np.ndarray,
    *,
    edge_margin: int = DEFAULT_EDGE_MARGIN,
    max_lag: int | None = None,
    lag_scale_px: float | None = None,
    sky_tilt_span_px_max: float = SKY_TILT_SPAN_PX_MAX,
) -> np.ndarray:
    """``[B, ny, nx]`` -> ``[B, 2]`` with columns ``(lag_norm, lag_px / max_lag)``."""
    imgs = np.asarray(images, dtype=np.float64)
    if imgs.ndim != 3:
        raise ValueError(f"expected [B, ny, nx], got {imgs.shape}")
    ny = int(imgs.shape[1])
    margin = max(0, int(edge_margin))
    if max_lag is None:
        max_lag = sky_xcorr_max_lag_px(
            ny,
            edge_margin=margin,
            sky_tilt_span_px_max=sky_tilt_span_px_max,
        )
    if lag_scale_px is None:
        lag_scale_px = sky_row_lag_extent_px(
            sky_tilt_span_px_max,
            ny,
            edge_margin=margin,
        )
    out = np.zeros((imgs.shape[0], 2), dtype=np.float64)
    for i in range(imgs.shape[0]):
        lag_px, lag_norm = skyline_tilt_features_for_image(
            imgs[i],
            edge_margin=margin,
            max_lag=max_lag,
            lag_scale_px=lag_scale_px,
            sky_tilt_span_px_max=sky_tilt_span_px_max,
        )
        out[i, 0] = lag_norm
        out[i, 1] = float(np.clip(lag_px / max(float(max_lag), 1.0), -2.0, 2.0))
    return out
