"""
Predict per-arm ``simple_apall`` trace-finder parameters from 2D images only.

Blue and red each get their own ``t_*`` vector (S/N and sensitivity differ along x).
Center is **not** predicted here — supplied externally (label center in training).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_extract.models.shared.profile_encoder import ProfileEncoder1d, build_arm_profiles
from ai_extract.training.trace_param_decode import PARAM_NAMES, norm_batch_to_params_list


@dataclass
class TraceParamOutput:
    trace_params_blue_norm: torch.Tensor  # (B, N_PARAMS)
    trace_params_red_norm: torch.Tensor  # (B, N_PARAMS)
    feat: torch.Tensor


class TraceParamViT(nn.Module):
    """Image → blue/red trace parameter vectors (normalized [0, 1])."""

    N_PARAMS = len(PARAM_NAMES)

    def __init__(
        self,
        ny: int = 160,
        embed_dim: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ny = ny
        self.pre = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=(1, 4), padding=2),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=(2, 2), padding=1),
            nn.GELU(),
        )
        self.patch = nn.Conv2d(48, embed_dim, kernel_size=(8, 15), stride=(8, 15))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 101, embed_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.profile_encoder = ProfileEncoder1d(in_channels=12, hidden=32, out_dim=32, ny=ny)
        self.profile_fc = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(32 * 16, 96),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        fusion_in = embed_dim + 96 + 32
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        # Arm conditioning: blue vs red (different noise/sensitivity along dispersion).
        self.head_blue = nn.Linear(64 + 2, self.N_PARAMS)
        self.head_red = nn.Linear(64 + 2, self.N_PARAMS)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        self._wavelength_ranges = [
            (0.00, 0.20),
            (0.20, 0.40),
            (0.40, 0.60),
            (0.60, 0.80),
            (0.80, 1.00),
        ]

    @staticmethod
    def _normalize_profile(p: torch.Tensor) -> torch.Tensor:
        med = p.median(dim=-1, keepdim=True).values
        std = p.std(dim=-1, keepdim=True).clamp_min(1e-6)
        return (p - med) / std

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        width = x.size(-1)
        blue = build_arm_profiles(
            x, (1, 2), width, self._wavelength_ranges, self._normalize_profile, science_channel=0
        )
        red = build_arm_profiles(
            x, (5, 6), width, self._wavelength_ranges, self._normalize_profile, science_channel=4
        )
        profiles = torch.cat([blue, red], dim=1)
        _map, prof_feat = self.profile_encoder(profiles)
        prof_pool = self.profile_fc(profiles)
        pre_in = torch.cat([x[:, 0:3], x[:, 4:7]], dim=1)
        y = self.pre(pre_in)
        y = self.patch(y).flatten(2).transpose(1, 2)
        b = y.size(0)
        cls = self.cls_token.expand(b, -1, -1)
        y = torch.cat([cls, y], dim=1) + self.pos_embed
        tok = self.norm(self.encoder(y)[:, 0])
        return self.fusion(torch.cat([tok, prof_pool, prof_feat], dim=1))

    def forward(self, x: torch.Tensor) -> TraceParamOutput:
        feat = self._encode(x)
        b = x.size(0)
        blue_arm = torch.tensor([1.0, 0.0], device=x.device, dtype=x.dtype).expand(b, -1)
        red_arm = torch.tensor([0.0, 1.0], device=x.device, dtype=x.dtype).expand(b, -1)
        tb = torch.sigmoid(self.head_blue(torch.cat([feat, blue_arm], dim=1)))
        tr = torch.sigmoid(self.head_red(torch.cat([feat, red_arm], dim=1)))
        return TraceParamOutput(trace_params_blue_norm=tb, trace_params_red_norm=tr, feat=feat)

    def decode_params_batch(
        self, out: TraceParamOutput, *, straight_through: bool = False
    ) -> tuple[list, list]:
        from ai_extract.training.trace_param_decode import straight_through_round_norm

        vb = out.trace_params_blue_norm
        vr = out.trace_params_red_norm
        if straight_through:
            vb = straight_through_round_norm(vb)
            vr = straight_through_round_norm(vr)
        return norm_batch_to_params_list(vb), norm_batch_to_params_list(vr)


def _migrate_head_8_to_9(
    old_w: torch.Tensor,
    old_b: torch.Tensor,
    new_w: torch.Tensor,
    new_b: torch.Tensor,
) -> None:
    """Map legacy 8-D head (…, ``sn_threshold``) → 9-D (…, ``t_width``, ``threshold``)."""
    if old_w.shape[0] != 8 or new_w.shape[0] != 9:
        return
    with torch.no_grad():
        new_w.zero_()
        new_b.zero_()
        new_w[:7] = old_w[:7]
        new_b[:7] = old_b[:7]
        new_w[8] = old_w[7]
        new_b[8] = old_b[7]
        # ``t_width`` row stays at init (≈ sigmoid(0) → mid-range after decode).


def load_trace_checkpoint_file(model, path, device):
    from ai_extract.training.checkpoints import load_checkpoint
    load_checkpoint(model, path, device)
    return [], []


def load_trace_param_vit_checkpoint(model, path, device):
    return load_trace_checkpoint_file(model, path, device)
