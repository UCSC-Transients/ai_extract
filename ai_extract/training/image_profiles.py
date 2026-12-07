"""Collapse 2D spectrogram arms to 1D profiles (image-only)."""
from __future__ import annotations

import numpy as np
import torch

from ai_extract.utils.flat_profile import get_collapsed_profile


def arm_science_channel(x: np.ndarray | torch.Tensor, arm: str = "blue") -> np.ndarray:
    """
    Primary science channel per arm from 8-channel frame or single-channel arm cube.
    blue: channel 0, red: channel 4 (Spectrum2DDataset layout).
    """
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if x.ndim == 2:
        return x.astype(np.float64)
    if x.ndim == 3:
        ch = 0 if arm == "blue" else 4
        if x.shape[0] <= ch:
            ch = 0
        return x[ch].astype(np.float64)
    raise ValueError(f"expected 2D or 3D arm image, got {x.shape}")


def collapsed_profiles_from_frame(
    blue: np.ndarray | torch.Tensor,
    red: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Median collapse on column-skysub science (dataset channel 0 / 4)."""
    return get_collapsed_profile(arm_science_channel(blue, "blue"), already_column_skysub=True), (
        get_collapsed_profile(arm_science_channel(red, "red"), already_column_skysub=True)
    )
