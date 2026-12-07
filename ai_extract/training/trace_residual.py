"""Trace curve residual loss (Stage 2): compare spines in pixel space, not coefficient MSE."""
from __future__ import annotations

import numpy as np
import torch


def legendre_offset_batch(x_norm: torch.Tensor, bcd: torch.Tensor) -> torch.Tensor:
    """
    Legendre trace offset along dispersion (a=0).

    bcd: (B, 3) coefficients (b, c, d) matching labels trace_*_b,c,d.
    x_norm: (nx,) in [-1, 1].
    Returns (B, nx) offset with mean removed along x (matches simulator).
    """
    if bcd.ndim != 2 or bcd.shape[1] != 3:
        raise ValueError(f"expected (B, 3) bcd, got {bcd.shape}")
    x = x_norm.view(1, -1)
    b, c, d = bcd[:, 0:1], bcd[:, 1:2], bcd[:, 2:3]
    trace = (
        b * x
        + c * (0.5 * (3.0 * x * x - 1.0))
        + d * (0.5 * (5.0 * x * x * x - 3.0 * x))
    )
    return trace - trace.mean(dim=-1, keepdim=True)


def trace_spine_y_batch(
    center_y: torch.Tensor,
    bcd: torch.Tensor,
    nx: int,
    *,
    x_norm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-column spine y (B, nx) = center_y + legendre_offset."""
    device = center_y.device
    if x_norm is None:
        x_norm = torch.linspace(-1.0, 1.0, nx, device=device, dtype=center_y.dtype)
    else:
        x_norm = x_norm.to(device=device, dtype=center_y.dtype)
    offset = legendre_offset_batch(x_norm, bcd)
    return center_y.unsqueeze(1) + offset


def trace_residual_loss(
    center_pred: torch.Tensor,
    pred_bcd: torch.Tensor,
    pred_rcd: torch.Tensor,
    center_true: torch.Tensor,
    true_bcd: torch.Tensor,
    true_rcd: torch.Tensor,
    nx: int,
    *,
    x_norm: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Mean |Δy| along dispersion, averaged over blue/red arms.

    Pred spines anchor at deploy ``center_pred``; truth at label ``center_true``.
    """
    y_pred_b = trace_spine_y_batch(center_pred, pred_bcd, nx, x_norm=x_norm)
    y_pred_r = trace_spine_y_batch(center_pred, pred_rcd, nx, x_norm=x_norm)
    y_true_b = trace_spine_y_batch(center_true, true_bcd, nx, x_norm=x_norm)
    y_true_r = trace_spine_y_batch(center_true, true_rcd, nx, x_norm=x_norm)
    err_b = (y_pred_b - y_true_b).abs().mean(dim=1)
    err_r = (y_pred_r - y_true_r).abs().mean(dim=1)
    return 0.5 * (err_b + err_r).mean()


def trace_residual_per_sample(
    center_y: torch.Tensor,
    pred_bcd: torch.Tensor,
    pred_rcd: torch.Tensor,
    true_bcd: torch.Tensor,
    true_rcd: torch.Tensor,
    nx: int,
) -> torch.Tensor:
    """Per-frame mean residual (B,) for metrics."""
    device = center_y.device
    x_norm = torch.linspace(-1.0, 1.0, nx, device=device, dtype=center_y.dtype)
    y_pred_b = trace_spine_y_batch(center_y, pred_bcd, nx, x_norm=x_norm)
    y_pred_r = trace_spine_y_batch(center_y, pred_rcd, nx, x_norm=x_norm)
    y_true_b = trace_spine_y_batch(center_y, true_bcd, nx, x_norm=x_norm)
    y_true_r = trace_spine_y_batch(center_y, true_rcd, nx, x_norm=x_norm)
    return 0.5 * ((y_pred_b - y_true_b).abs().mean(dim=1) + (y_pred_r - y_true_r).abs().mean(dim=1))


def legendre_offset_np(x_norm: np.ndarray, bcd: np.ndarray) -> np.ndarray:
    """Offset along x for (b,c,d); mean removed (matches simulator)."""
    b, c, d = float(bcd[0]), float(bcd[1]), float(bcd[2])
    trace = (
        b * x_norm
        + c * (0.5 * (3.0 * x_norm**2 - 1.0))
        + d * (0.5 * (5.0 * x_norm**3 - 3.0 * x_norm))
    )
    return trace - float(np.mean(trace))


def trace_spine_y_np(center_y: float, bcd: np.ndarray, nx: int) -> np.ndarray:
    """Spine y(x) length nx."""
    x_norm = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    return center_y + legendre_offset_np(x_norm, bcd)


def flat_center_spine_np(center_y: float, nx: int) -> np.ndarray:
    """Constant spine (deploy center with zero trace offset)."""
    return np.full(nx, float(center_y), dtype=np.float64)


def combined_arm_residuals_np(
    y_pred_b: np.ndarray,
    y_true_b: np.ndarray,
    y_pred_r: np.ndarray,
    y_true_r: np.ndarray,
) -> np.ndarray:
    """Per-column mean |Δy| across blue/red arms, shape (nx,)."""
    return 0.5 * (np.abs(y_pred_b - y_true_b) + np.abs(y_pred_r - y_true_r))
