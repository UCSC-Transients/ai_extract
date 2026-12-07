"""Stage 1 center model — thin wrapper over unified SpectrumExtractionViT."""
from __future__ import annotations

import torch
import torch.nn as nn

from ai_extract.models.spectrum_extraction_vit import ExtractionOutput, SpectrumExtractionViT


class CenterViTWithProfiles(nn.Module):
    """Backward-compatible alias: returns (center_blue, center_red) only."""

    def __init__(self, y_min=60.0, y_max=100.0, **kwargs):
        super().__init__()
        self.core = SpectrumExtractionViT(y_min=y_min, y_max=y_max, **kwargs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.core(x)
        return out.center_blue, out.center_red

    def forward_full(self, x: torch.Tensor) -> ExtractionOutput:
        return self.core(x)
