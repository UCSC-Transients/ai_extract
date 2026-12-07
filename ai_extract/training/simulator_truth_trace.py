"""
Truth trace from synthetic data generation (labels), not from re-tracing the image.

The 2D frames were built with ``sn_trace = sn_pos + legendre_trace(x_norm)`` in the
simulator; ``center_y`` and ``trace_*_b,c,d`` in ``labels.csv`` are that ground truth.
"""
from __future__ import annotations

import numpy as np
import torch

from ai_extract.training.trace_residual import trace_spine_y_np


def simulator_spine_y(center_y: float, trace_bcd: np.ndarray, nx: int) -> np.ndarray:
    """Per-column y(x) in simulator convention (x_norm in [-1, 1])."""
    return trace_spine_y_np(float(center_y), np.asarray(trace_bcd, dtype=np.float64).ravel()[:3], nx)


def simulator_spine_pair_from_labels(
    center_y: float,
    trace_blue: np.ndarray,
    trace_red: np.ndarray,
    nx: int,
) -> tuple[np.ndarray, np.ndarray]:
    return simulator_spine_y(center_y, trace_blue, nx), simulator_spine_y(center_y, trace_red, nx)


def simulator_spine_batch(
    center_y: torch.Tensor,
    trace_blue: torch.Tensor,
    trace_red: torch.Tensor,
    nx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, nx) blue/red simulator truth spines on ``center_y``'s device."""
    from ai_extract.training.trace_residual import trace_spine_y_batch

    return (
        trace_spine_y_batch(center_y, trace_blue, nx),
        trace_spine_y_batch(center_y, trace_red, nx),
    )


def vit_intermediate_spine_batch(
    center_anchor: torch.Tensor,
    trace_blue: torch.Tensor,
    trace_red: torch.Tensor,
    nx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ViT trace-head decode (images → coeffs → spine).

    ``center_anchor`` is usually deploy ``center_pred`` (image-only path), not label ``center_y``.
    """
    from ai_extract.training.trace_residual import trace_spine_y_batch

    y_b = trace_spine_y_batch(center_anchor, trace_blue, nx)
    y_r = trace_spine_y_batch(center_anchor, trace_red, nx)
    return y_b, y_r
