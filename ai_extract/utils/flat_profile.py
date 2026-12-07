"""
Canonical spatial profile from 2D science images (single path for all stages).

1. Column-by-column sky: median along spatial axis per wavelength column.
2. Median along dispersion on the flat 2D image.

Channel 0 of Spectrum2DDataset is column-skysubtracted science; collapse is median only.
Tilted skylines in raw FITS are only partially removed per column (expected oversub near lines).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import find_peaks


def column_sky_subtract(image: np.ndarray) -> np.ndarray:
    """
    Subtract per-column spatial median (sky estimate at each wavelength).

    image : (ny, nx) — raw or science counts; nx = dispersion, ny = spatial.
    """
    if image.ndim != 2:
        raise ValueError(f"expected 2D image (ny, nx), got shape {image.shape}")
    img = image.astype(np.float64)
    sky = np.median(img, axis=0)
    return img - sky


flat_science_image = column_sky_subtract


def get_collapsed_profile(
    image: np.ndarray,
    *,
    already_column_skysub: bool = False,
) -> np.ndarray:
    """
    Length-ny spatial profile.

    If ``already_column_skysub`` is False (default), apply column sky subtract first.
    Set True when input is already from ``column_sky_subtract`` (dataset channel 0).
    """
    if already_column_skysub:
        flat = image.astype(np.float64)
    else:
        flat = column_sky_subtract(image)
    return np.median(flat, axis=1)


def get_collapsed_profile_batch(
    images: np.ndarray,
    *,
    already_column_skysub: bool = False,
) -> np.ndarray:
    """[B, ny, nx] -> [B, ny]."""
    if images.ndim != 3:
        raise ValueError(f"expected [B, ny, nx], got {images.shape}")
    return np.stack(
        [
            get_collapsed_profile(images[i], already_column_skysub=already_column_skysub)
            for i in range(images.shape[0])
        ],
        axis=0,
    )


def collapsed_profile_from_tensor(
    x: torch.Tensor,
    channel: int,
    *,
    already_column_skysub: bool = True,
) -> torch.Tensor:
    """[B, C, ny, nx] -> [B, ny]; training tensors use column-skysub channel 0/4."""
    imgs = x[:, channel].detach().cpu().numpy()
    prof = get_collapsed_profile_batch(imgs, already_column_skysub=already_column_skysub)
    return torch.from_numpy(prof).to(device=x.device, dtype=x.dtype)


def search_band_peak_indices(
    profile: np.ndarray,
    *,
    y_lo: int | None = None,
    y_hi: int | None = None,
    prominence_mult: float = 1.5,
) -> list[int]:
    """Peaks in classical search band on linearly detrended profile (host shoulders)."""
    from ai_extract.training.peak_morphology import _detrend_search_band
    from ai_extract.training.stage1_bounds import SEARCH_Y_HI, SEARCH_Y_LO

    profile = _detrend_search_band(profile)
    y0 = int(SEARCH_Y_LO if y_lo is None else y_lo)
    y1 = int(SEARCH_Y_HI if y_hi is None else y_hi)
    sl = profile[y0 : y1 + 1].astype(np.float64)
    res = sl - float(np.percentile(sl, 20))
    noise = float(np.median(np.abs(res - np.median(res))) * 1.48)
    prom = max(noise * prominence_mult, 1e-6)
    peaks_sl, _props = find_peaks(res, prominence=prom, width=1.0, distance=3)
    return [int(p) + y0 for p in peaks_sl]


def pick_search_band_y(
    profile: np.ndarray,
    *,
    y_lo: int | None = None,
    y_hi: int | None = None,
    prominence_mult: float = 1.5,
) -> float:
    """Highest-prominence search-band peak on detrended profile, else band argmax."""
    from ai_extract.training.peak_morphology import _detrend_search_band
    from ai_extract.training.stage1_bounds import SEARCH_Y_HI, SEARCH_Y_LO

    profile = _detrend_search_band(profile)
    y0 = int(SEARCH_Y_LO if y_lo is None else y_lo)
    y1 = int(SEARCH_Y_HI if y_hi is None else y_hi)
    sl = profile[y0 : y1 + 1].astype(np.float64)
    res = sl - float(np.percentile(sl, 20))
    noise = float(np.median(np.abs(res - np.median(res))) * 1.48)
    prom = max(noise * prominence_mult, 1e-6)
    peaks_sl, props = find_peaks(res, prominence=prom, width=1.0, distance=3)
    if len(peaks_sl):
        prom_arr = props.get("prominences", np.zeros(len(peaks_sl)))
        return float(int(peaks_sl[int(np.argmax(prom_arr))]) + y0)
    return float(int(np.argmax(res)) + y0)
