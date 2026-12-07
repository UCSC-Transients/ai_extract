"""Finite-difference spectrum loss w.r.t. ``b_sample`` (apall is not differentiable)."""
from __future__ import annotations

import torch

from ai_extract.models.stage3_spectrum_loss import spectrum_loss
from ai_extract.training.deploy_geometry import DeployGeometry
from ai_extract.training.stage4_extraction import extract_spectrum_pair, project_bg_sample


def spectrum_pair_total_loss(
    *,
    root: str,
    row,
    geom: DeployGeometry,
    width_px: float,
    b_sample: list[float],
    truth_b: torch.Tensor,
    truth_r: torch.Tensor,
    loss_kwargs: dict,
) -> float:
    """Scalar ``spectrum_loss`` total for blue+red at fixed geometry and ``b_sample``."""
    try:
        b_spec, b_err, r_spec, r_err = extract_spectrum_pair(
            root,
            row,
            geom=geom,
            width_px=width_px,
            b_sample=b_sample,
            verbose=False,
        )
    except Exception:
        return float("inf")
    lb = spectrum_loss(
        torch.tensor(b_spec, dtype=torch.float32),
        truth_b.view(-1),
        torch.tensor(b_err, dtype=torch.float32),
        **loss_kwargs,
    )
    lr = spectrum_loss(
        torch.tensor(r_spec, dtype=torch.float32),
        truth_r.view(-1),
        torch.tensor(r_err, dtype=torch.float32),
        **loss_kwargs,
    )
    L = 0.5 * (lb["total"].item() + lr["total"].item())
    return float(L) if torch.isfinite(torch.tensor(L)) else float("inf")


def finite_diff_bsample_spectrum_loss(
    b_pred: torch.Tensor,
    *,
    root: str,
    row,
    geom: DeployGeometry,
    width_px: float,
    truth_b: torch.Tensor,
    truth_r: torch.Tensor,
    loss_kwargs: dict,
    eps: float = 0.5,
) -> torch.Tensor:
    """
    ``sum_i (dL/db_i) * b_pred_i`` with ``dL/db_i`` from central-difference apall probes.
    """
    b0 = [float(x) for x in b_pred.detach().cpu().view(-1).tolist()]
    L0 = spectrum_pair_total_loss(
        root=root,
        row=row,
        geom=geom,
        width_px=width_px,
        b_sample=project_bg_sample(width_px, b0),
        truth_b=truth_b,
        truth_r=truth_r,
        loss_kwargs=loss_kwargs,
    )
    grad = torch.zeros_like(b_pred)
    for i in range(4):
        bp = list(b0)
        bp[i] = float(bp[i]) + float(eps)
        L1 = spectrum_pair_total_loss(
            root=root,
            row=row,
            geom=geom,
            width_px=width_px,
            b_sample=project_bg_sample(width_px, bp),
            truth_b=truth_b,
            truth_r=truth_r,
            loss_kwargs=loss_kwargs,
        )
        if torch.isfinite(torch.tensor(L1)) and torch.isfinite(torch.tensor(L0)):
            grad[i] = (L1 - L0) / float(eps)
    return (grad.detach() * b_pred).sum()
