"""Build multi-task supervision targets from merged label rows."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch


@dataclass
class ExtractionTargets:
    center_y: torch.Tensor
    trace_blue: torch.Tensor | None
    trace_red: torch.Tensor | None
    has_trace: torch.Tensor
    peak_index: torch.Tensor  # [B] int64 peak token index nearest center_y
    obs_keys: list[str] | None = None  # per-sample id, e.g. obs0001


def peak_index_from_center(
    center_y: torch.Tensor,
    peak_y_norm: torch.Tensor,
    ny: int,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """peak_y_norm: [B, n_peaks]. Target index = argmin |y_px - center| among valid tokens."""
    y_px = peak_y_norm * float(max(ny - 1, 1))
    c = center_y.unsqueeze(1)
    dist = (y_px - c).abs()
    if valid is not None:
        dist = dist.masked_fill(~valid, 1e6)
    return dist.argmin(dim=1)


def targets_from_row(row: pd.Series, center_y: float, ny: int = 160) -> dict:
    out = {"center_y": center_y}
    if all(c in row.index for c in ("trace_b_b", "trace_b_c", "trace_b_d")):
        out["trace_blue"] = [float(row["trace_b_b"]), float(row["trace_b_c"]), float(row["trace_b_d"])]
    if all(c in row.index for c in ("trace_r_b", "trace_r_c", "trace_r_d")):
        out["trace_red"] = [float(row["trace_r_b"]), float(row["trace_r_c"]), float(row["trace_r_d"])]
    return out


def collate_targets(
    centers: list[float],
    traces_b: list[list[float] | None],
    traces_r: list[list[float] | None],
    peak_indices: list[int],
) -> ExtractionTargets:
    center_y = torch.tensor(centers, dtype=torch.float32)
    has_trace = torch.tensor([t is not None for t in traces_b], dtype=torch.bool)
    tb = torch.zeros(len(centers), 3, dtype=torch.float32)
    tr = torch.zeros(len(centers), 3, dtype=torch.float32)
    for i, (b, r) in enumerate(zip(traces_b, traces_r)):
        if b is not None:
            tb[i] = torch.tensor(b, dtype=torch.float32)
        if r is not None:
            tr[i] = torch.tensor(r, dtype=torch.float32)
    return ExtractionTargets(
        center_y=center_y,
        trace_blue=tb,
        trace_red=tr,
        has_trace=has_trace,
        peak_index=torch.tensor(peak_indices, dtype=torch.long),
    )
