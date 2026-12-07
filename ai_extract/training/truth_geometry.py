"""Simulator truth center + Legendre trace for Stage 4 (no image-based trace find)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai_extract.training.trace_finder_params import TraceFinderParams


@dataclass(frozen=True)
class TruthGeometry:
    center_blue: float
    center_red: float
    legendre_blue: tuple[float, float, float]
    legendre_red: tuple[float, float, float]
    tp_blue: TraceFinderParams
    tp_red: TraceFinderParams

    @property
    def center_mean(self) -> float:
        return 0.5 * (self.center_blue + self.center_red)

    def spine_blue(self, nx: int) -> np.ndarray:
        return legendre_spine_y(self.center_blue, self.legendre_blue, nx)

    def spine_red(self, nx: int) -> np.ndarray:
        return legendre_spine_y(self.center_red, self.legendre_red, nx)


def legendre_spine_y(center: float, bcd: tuple[float, float, float], nx: int) -> np.ndarray:
    """Per-column trace y(x) — same Legendre convention as ``simple_apall`` external trace."""
    x_norm = np.linspace(-1.0, 1.0, int(nx))
    b, c, d = (float(bcd[0]), float(bcd[1]), float(bcd[2]))
    offset = (
        b * x_norm
        + c * 0.5 * (3.0 * x_norm**2 - 1.0)
        + d * 0.5 * (5.0 * x_norm**3 - 3.0 * x_norm)
    )
    offset = offset - np.mean(offset)
    return float(center) + offset


def _legendre_from_row(row, prefix: str) -> tuple[float, float, float]:
    return (
        float(row[f"{prefix}_b"]),
        float(row[f"{prefix}_c"]),
        float(row[f"{prefix}_d"]),
    )


def truth_geometry_from_row(row, nx: int, tp: TraceFinderParams | None = None) -> TruthGeometry:
    tp = tp or TraceFinderParams()
    center_b = float(row.get("center_b", row.get("center_y", 80.0)))
    center_r = float(row.get("center_r", row.get("center_y", 80.0)))
    return TruthGeometry(
        center_blue=center_b,
        center_red=center_r,
        legendre_blue=_legendre_from_row(row, "trace_b"),
        legendre_red=_legendre_from_row(row, "trace_r"),
        tp_blue=tp,
        tp_red=tp,
    )
