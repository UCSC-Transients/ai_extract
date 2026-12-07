"""Geometry supervision and trace diagnostics preserved from the historical trainer."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from ai_extract.training.trace_stability import TraceStabilitySpec
DEFAULT_TRACE_STABILITY = TraceStabilitySpec()

def trace_curve_chi2(pred_bcd: torch.Tensor, true_bcd: torch.Tensor) -> torch.Tensor:
    """Mean squared spine-offset between predicted and label Legendre coefficients."""
    pred_bcd = pred_bcd.reshape(-1, 3)
    true_bcd = true_bcd.reshape(-1, 3)
    x_norm = torch.linspace(-1.0, 1.0, 1200, device=pred_bcd.device, dtype=pred_bcd.dtype)

    def off(bcd: torch.Tensor) -> torch.Tensor:
        b = bcd[:, 0:1]
        c = bcd[:, 1:2]
        d = bcd[:, 2:3]
        p1 = x_norm.view(1, -1)
        p2 = 0.5 * (3.0 * p1 * p1 - 1.0)
        p3 = 0.5 * (5.0 * p1 * p1 * p1 - 3.0 * p1)
        o = b * p1 + c * p2 + d * p3
        return o - o.mean(dim=1, keepdim=True)

    return (off(pred_bcd) - off(true_bcd)).pow(2).mean()

def spine_residual_stats(
    residuals: list[float],
    *,
    stab_spec: TraceStabilitySpec = DEFAULT_TRACE_STABILITY,
) -> dict[str, float]:
    """Summarize per-frame aptrace spine residuals (Stage 2/3 convention)."""
    arr = np.asarray(residuals, dtype=np.float64)
    valid = arr[np.isfinite(arr) & (arr < stab_spec.invalid_loss * 0.5)]
    n_unstable = float(arr.size - valid.size)
    if valid.size == 0:
        bad = float(stab_spec.invalid_loss)
        return {
            "n": 0.0,
            "median": bad,
            "p90": bad,
            "mean": bad,
            "max": bad,
            "n_unstable": float(arr.size),
        }
    return {
        "n": float(valid.size),
        "median": float(np.median(valid)),
        "p90": float(np.percentile(valid, 90)),
        "mean": float(np.mean(valid)),
        "max": float(np.max(valid)),
        "n_unstable": n_unstable,
    }

def stage3_checkpoint_score(
    spine_stats: dict[str, float],
    *,
    metric: str = "composite",
    unstable_weight: float = 0.5,
) -> float:
    m = str(metric).strip().lower()
    if m == "p90":
        base = float(spine_stats.get("p90", 0.0))
    else:
        base = float(spine_stats.get("median", 0.0))
    if m == "composite":
        base += float(unstable_weight) * float(spine_stats.get("n_unstable", 0.0))
    return base

def label_geometry_loss(
    *,
    cb: torch.Tensor,
    cr: torch.Tensor,
    tb: torch.Tensor,
    tr: torch.Tensor,
    center_t: torch.Tensor,
    trace_bt: torch.Tensor,
    trace_rt: torch.Tensor,
    huber: nn.Module,
    w_center: float,
    w_trace: float,
    freeze_centers: bool,
    freeze_trace: bool,
) -> torch.Tensor:
    """Stage 3 loss: truth center + truth trace only (no extraction)."""
    loss = torch.tensor(0.0, device=cb.device)
    if not freeze_centers:
        ct = center_t.reshape(-1)
        loss = loss + float(w_center) * 0.5 * (
            huber(cb.reshape(-1), ct) + huber(cr.reshape(-1), ct)
        )
    if not freeze_trace:
        loss = loss + float(w_trace) * 0.5 * (
            trace_curve_chi2(tb, trace_bt) + trace_curve_chi2(tr, trace_rt)
        )
    return loss
