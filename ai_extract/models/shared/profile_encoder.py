"""Full-resolution 1D profile encoder (ny=160) for centering and aperture stages."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ai_extract.utils.flat_profile import get_collapsed_profile


class ProfileEncoder1d(nn.Module):
    """
    Input: [B, C, ny] multi-band collapsed profiles.
    Output:
      map_feat: [B, hidden, ny] — kept at full spatial resolution for future aperture heads
      global_feat: [B, out_dim] — attention-pooled summary for fusion
    """

    def __init__(self, in_channels: int = 12, hidden: int = 32, out_dim: int = 96, ny: int = 160):
        super().__init__()
        self.ny = ny
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.attn_logits = nn.Conv1d(hidden, 1, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, out_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, profiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(profiles)
        w = torch.softmax(self.attn_logits(h), dim=-1)
        attn_pool = (h * w).sum(dim=-1)
        mean_pool = h.mean(dim=-1)
        global_feat = self.proj(torch.cat([attn_pool, mean_pool], dim=1))
        return h, global_feat


def build_arm_profiles(
    x: torch.Tensor,
    arm_edge: tuple[int, int],
    width: int,
    ranges: list[tuple[float, float]],
    normalize_fn,
    *,
    science_channel: int | None = None,
) -> torch.Tensor:
    """Stack trace + sub-band normalized profiles for one arm; returns [B, 6, ny]."""
    edge, edge2 = arm_edge
    arm_img = x[:, edge] + 0.5 * x[:, edge2]
    if science_channel is not None:
        trace_list = [
            get_collapsed_profile(
                x[i, science_channel].detach().cpu().numpy(), already_column_skysub=True
            )
            for i in range(x.size(0))
        ]
        trace_t = torch.from_numpy(np.stack(trace_list, axis=0)).to(
            device=x.device, dtype=arm_img.dtype
        )
        channels = [normalize_fn(trace_t)]
    else:
        channels = [normalize_fn(arm_img.sum(dim=-1))]
    for lo, hi in ranges:
        x0 = int(round(lo * width))
        x1 = int(round(hi * width))
        if x1 <= x0:
            x1 = min(x0 + 1, width)
        sub = arm_img[:, x0:x1].sum(dim=-1)
        if sub.shape[-1] < 1:
            sub = arm_img.sum(dim=-1)
        channels.append(normalize_fn(sub))
    return torch.stack(channels, dim=1)
