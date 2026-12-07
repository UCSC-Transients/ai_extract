"""Stage 1 auxiliary losses (inference-safe; no sn_pos/gal_pos)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

CHIP_CENTER_PX = 80.0


def tail_weighted_center_loss(
    pred_blue: torch.Tensor,
    pred_red: torch.Tensor,
    target: torch.Tensor,
    *,
    tail_threshold_px: float = 3.0,
    tail_boost: float = 4.0,
    beta: float = 1.0,
) -> torch.Tensor:
    """Smooth L1 on per-sample max(blue, red) error; upweight large errors (outliers)."""
    err = torch.maximum((pred_blue - target).abs(), (pred_red - target).abs())
    w = 1.0 + tail_boost * (err.detach() > tail_threshold_px).float()
    return (w * F.smooth_l1_loss(err, torch.zeros_like(err), beta=beta, reduction="none")).mean()


def anti_center_default_loss(
    pred_y: torch.Tensor,
    peak_confidence: torch.Tensor,
    *,
    chip_center: float = CHIP_CENTER_PX,
    conf_threshold: float = 0.35,
) -> torch.Tensor:
    """Penalize predictions near chip center when peak softmax confidence is low."""
    low_conf = peak_confidence < conf_threshold
    if not low_conf.any():
        return pred_y.sum() * 0.0
    dist = (pred_y[low_conf] - chip_center).abs()
    return (torch.relu(2.0 - dist) ** 2).mean()


def narrow_peak_hinge_loss(
    pred_y: torch.Tensor,
    peak_y_norm: torch.Tensor,
    peak_width: torch.Tensor,
    peak_valid: torch.Tensor | None,
    *,
    ny: int = 160,
    width_ref: float = 0.02,
    margin_px: float = 1.0,
) -> torch.Tensor:
    """
    When multiple peaks exist, prefer narrow peaks: hinge on width at predicted y vs ref.
    Uses only token morphology (no galaxy labels).
    """
    y_px = peak_y_norm * float(max(ny - 1, 1))
    if peak_valid is not None:
        n_valid = peak_valid.sum(dim=1)
        multi = n_valid >= 2
    else:
        multi = torch.ones(pred_y.size(0), dtype=torch.bool, device=pred_y.device)
    if not multi.any():
        return pred_y.sum() * 0.0
    dist = (y_px - pred_y.unsqueeze(1)).abs()
    if peak_valid is not None:
        dist = dist.masked_fill(~peak_valid, 1e6)
    idx = dist.argmin(dim=1)
    w_chosen = peak_width.gather(1, idx.unsqueeze(1)).squeeze(1)
    penalty = torch.relu(w_chosen - width_ref)
    return penalty[multi].mean()
