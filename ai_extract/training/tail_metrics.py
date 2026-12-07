"""Tail-focused center error metrics (prefer over mean/RMS when outliers matter)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TailMetricResult:
    n: int
    median_max_err: float
    p90_max_err: float
    p95_max_err: float
    max_err: float
    mae_reg_mean: float
    n_tail_3px: int
    n_tail_5px: int
    tail_score: float
    passes_gate: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "n": self.n,
            "median_max_err": self.median_max_err,
            "p90_max_err": self.p90_max_err,
            "p95_max_err": self.p95_max_err,
            "max_err": self.max_err,
            "mae_reg_mean": self.mae_reg_mean,
            "n_tail_3px": self.n_tail_3px,
            "n_tail_5px": self.n_tail_5px,
            "tail_score": self.tail_score,
            "passes_gate": self.passes_gate,
        }


def compute_tail_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    *,
    gate_median: float = 1.0,
    gate_p90: float = 2.0,
    gate_n_tail_5: int = 0,
) -> TailMetricResult:
    """pred, true: per-sample center y (1D). Uses |pred - true| as max_err per sample."""
    pred = np.asarray(pred, dtype=np.float64).ravel()
    true = np.asarray(true, dtype=np.float64).ravel()
    err = np.abs(pred - true)
    n = err.size
    if n == 0:
        return TailMetricResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, False)

    n3 = int(np.sum(err >= 3.0))
    n5 = int(np.sum(err >= 5.0))
    p90 = float(np.percentile(err, 90))
    med = float(np.median(err))
    tail_score = p90 + 0.5 * (n5 / n)
    passes = med < gate_median and p90 < gate_p90 and n5 <= gate_n_tail_5
    return TailMetricResult(
        n=n,
        median_max_err=med,
        p90_max_err=p90,
        p95_max_err=float(np.percentile(err, 95)),
        max_err=float(np.max(err)),
        mae_reg_mean=float(np.mean(err)),
        n_tail_3px=n3,
        n_tail_5px=n5,
        tail_score=tail_score,
        passes_gate=passes,
    )
