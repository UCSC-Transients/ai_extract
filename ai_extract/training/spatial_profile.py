"""Collapse 2D spectrogram images to 1D spatial profiles (along dispersion axis)."""
from __future__ import annotations

import numpy as np
import torch

from ai_extract.utils.flat_profile import get_collapsed_profile, get_collapsed_profile_batch


def collapse_spatial_profile_2d(img: np.ndarray, method: str = "flat") -> np.ndarray:
    """
    Parameters
    ----------
    img : (ny, nx) with nx = dispersion (longer axis, e.g. 1200) and ny = spatial (e.g. 160).
    method : ``flat`` (default, canonical), ``median`` (raw median, no sky flatten), or ``sum``.
    """
    if img.ndim != 2:
        raise ValueError(f"expected 2D image, got shape {img.shape}")
    if method in ("flat", "trace"):
        return get_collapsed_profile(img)
    if method == "sum":
        return img.sum(axis=1)
    return np.median(img.astype(np.float64), axis=1)


def collapse_spatial_profile_batch(
    x: torch.Tensor,
    channel_slice: slice,
    method: str = "flat",
) -> torch.Tensor:
    """x : [B, C, ny, nx] -> [B, ny] using first channel in slice."""
    if method in ("flat", "trace"):
        ch = int(channel_slice.start if channel_slice.start is not None else 0)
        imgs = x[:, ch].detach().cpu().numpy()
        prof = get_collapsed_profile_batch(imgs, already_column_skysub=True)
        return torch.from_numpy(prof).to(device=x.device, dtype=x.dtype)
    arm = x[:, channel_slice]
    if method == "sum":
        return arm.sum(dim=1).sum(dim=-1)
    return arm.mean(dim=1).mean(dim=-1)


def collapse_flat_profile_batch_blue(x: torch.Tensor) -> torch.Tensor:
    """Flat profile [B, ny] from blue science channel (index 0)."""
    return collapse_spatial_profile_batch(x, slice(0, 1), method="flat")


def collapse_flat_profile_batch_red(x: torch.Tensor) -> torch.Tensor:
    """Flat profile [B, ny] from red science channel (index 4)."""
    return collapse_spatial_profile_batch(x, slice(4, 5), method="flat")
