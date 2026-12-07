"""Deploy-time geometry: per-arm center + trace (Stage 3+)."""
from __future__ import annotations

from dataclasses import dataclass

from ai_extract.training.trace_finder_params import TraceFinderParams


@dataclass(frozen=True)
class DeployGeometry:
    center_blue: float
    center_red: float
    tp_blue: TraceFinderParams
    tp_red: TraceFinderParams

    @property
    def center_mean(self) -> float:
        return 0.5 * (self.center_blue + self.center_red)
