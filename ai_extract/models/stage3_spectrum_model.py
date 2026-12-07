import numpy as np
import torch
import torch.nn as nn

from ai_extract.utils.flat_profile import get_collapsed_profile
import torch.nn.functional as F


class Stage3SpectrumViT(nn.Module):
    """
    Stage 3 model: center + trace + width + background (b_sample) prediction.

    Outputs
    -------
    center_blue_px, center_red_px : (B,)
    trace_blue_bcd, trace_red_bcd : (B, 3) in simulator-like ranges
    width_pix : (B,) shared between arms
    b_sample : (B, 4) shared offsets relative to trace center in pixels
    """

    # Metadata passed via context_from_row (see LABEL_CONTEXT_DIM).
    CONTEXT_DIM = 5

    def __init__(
        self,
        y_min=60.0,
        y_max=100.0,
        width_min=1.5,
        width_max=16.0,
        ap_edge_min=0.5,
        ap_edge_max=8.0,
        embed_dim=128,
        nhead=8,
        num_layers=4,
        ff_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.width_min = float(width_min)
        self.width_max = float(width_max)
        self.ap_edge_min = float(ap_edge_min)
        self.ap_edge_max = float(ap_edge_max)

        # Match Stage 2 backbone for explicitly validated backbone transfer.
        self.pre = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=5, stride=(1, 4), padding=2),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=(2, 2), padding=1),
            nn.GELU(),
        )
        self.patch = nn.Conv2d(48, embed_dim, kernel_size=(8, 15), stride=(8, 15))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 101, embed_dim))

        enc = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        self.profile_conv = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.profile_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16, 96),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.peak_fc = nn.Sequential(
            nn.Linear(12, 32),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + 96 + 32, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
        )

        # Keep Stage1/2 key names for checkpoint compatibility
        self.head_blue = nn.Linear(64, 1)
        self.head_red = nn.Linear(64, 1)
        self.trace_blue = nn.Linear(64, 3)
        self.trace_red = nn.Linear(64, 3)

        # New Stage 3 heads
        self.width_head = nn.Linear(64, 1)
        self.ap_low_head = nn.Linear(64, 1)
        self.ap_high_head = nn.Linear(64, 1)
        self.bsample_head = nn.Linear(64, 4)
        # Profile-first background head (Stage 4): prof + peaks + label ctx + sky-row lag.
        self.LABEL_CONTEXT_DIM = 5
        self.SKY_LAG_DIM = 4
        bsample_in = 96 + 32 + self.LABEL_CONTEXT_DIM + self.SKY_LAG_DIM
        self.bsample_profile = nn.Sequential(
            nn.LayerNorm(bsample_in),
            nn.Linear(bsample_in, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 4),
        )
        # Direct scenario -> raw band offsets (galaxy side, flux ratio, sky level).
        self.bsample_context_raw = nn.Linear(self.LABEL_CONTEXT_DIM, 4)
        nn.init.normal_(self.bsample_context_raw.weight, std=0.25)
        nn.init.zeros_(self.bsample_context_raw.bias)
        # Legacy metadata bias on fusion path (Stage 3 full forward / Stage 5 aperture).
        self.bsample_context = nn.Linear(self.LABEL_CONTEXT_DIM, 64)
        nn.init.normal_(self.bsample_context.weight, std=0.02)
        nn.init.zeros_(self.bsample_context.bias)

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    @staticmethod
    def _normalize_profile(p):
        med = p.median(dim=-1, keepdim=True).values
        std = p.std(dim=-1, keepdim=True).clamp_min(1e-6)
        return (p - med) / std

    def _flat_profile_batch(self, raw: torch.Tensor, arm: int) -> torch.Tensor:
        imgs = raw[:, arm].detach().cpu().numpy()
        prof = np.stack(
            [get_collapsed_profile(imgs[i], already_column_skysub=True) for i in range(imgs.shape[0])],
            axis=0,
        )
        return torch.from_numpy(prof).to(device=raw.device, dtype=raw.dtype)

    def _extract_profiles(self, raw):
        width = raw.size(-1)
        ranges = [(0.00, 0.20), (0.20, 0.40), (0.40, 0.60), (0.60, 0.80), (0.80, 1.00)]
        prof_channels = []
        for arm in (0, 1):
            prof_channels.append(self._normalize_profile(self._flat_profile_batch(raw, arm)))
            for lo, hi in ranges:
                x0 = int(round(lo * width))
                x1 = int(round(hi * width))
                sub = raw[:, arm, :, x0:x1].sum(dim=-1)
                prof_channels.append(self._normalize_profile(sub))
        profiles = torch.stack(prof_channels, dim=1)
        prof_feat = self.profile_fc(self.profile_conv(profiles))

        hints = []
        ny = profiles.size(-1)
        for arm_idx in (0, 6):
            p = profiles[:, arm_idx]
            vals, idxs = torch.topk(p, k=3, dim=-1)
            idxs = idxs.float() / float(max(ny - 1, 1))
            vals = torch.tanh(vals)
            hints.append(idxs)
            hints.append(vals)
        peak_hints = torch.cat(hints, dim=-1)
        peak_feat = self.peak_fc(peak_hints)
        return prof_feat, peak_feat

    def _fusion_feat(self, x: torch.Tensor) -> torch.Tensor:
        raw = torch.stack([x[:, 0], x[:, 4]], dim=1)
        prof_feat, peak_feat = self._extract_profiles(raw)
        y = self.pre(raw)
        y = self.patch(y)
        y = y.flatten(2).transpose(1, 2)
        b = y.size(0)
        cls = self.cls_token.expand(b, -1, -1)
        y = torch.cat([cls, y], dim=1) + self.pos_embed
        y = self.encoder(y)
        y = self.norm(y[:, 0])
        return self.fusion(torch.cat([y, prof_feat, peak_feat], dim=1))

    def _science_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Blue+red science channels from 8-channel frame or 2-arm cube."""
        if x.size(1) == 2:
            return x
        return torch.stack([x[:, 0], x[:, 4]], dim=1)

    def _sky_row_lag_batch(self, raw: torch.Tensor) -> torch.Tensor:
        """``raw`` [B, 2, ny, nx] science blue+red -> ``[B, 4]`` lag features (2 per arm)."""
        from ai_extract.training.sky_row_correlation import skyline_tilt_features_batch

        b = raw.size(0)
        out = np.zeros((b, 4), dtype=np.float64)
        for arm in range(2):
            feats = skyline_tilt_features_batch(raw[:, arm].detach().cpu().numpy())
            out[:, arm * 2 : arm * 2 + 2] = feats
        return torch.from_numpy(out).to(device=raw.device, dtype=raw.dtype)

    def bsample_from_raw(self, raw_b: torch.Tensor, width_px: torch.Tensor) -> torch.Tensor:
        """Map unconstrained ``raw_b`` (B, 4) to ordered ``b_sample`` offsets."""
        half_w = 0.5 * width_px.view(-1, 1)
        inner_gap_neg = 1.0 + 8.0 * torch.sigmoid(raw_b[:, 0:1])
        outer_gap_neg = 1.0 + 20.0 * torch.sigmoid(raw_b[:, 1:2])
        inner_gap_pos = 1.0 + 8.0 * torch.sigmoid(raw_b[:, 2:3])
        outer_gap_pos = 1.0 + 20.0 * torch.sigmoid(raw_b[:, 3:4])
        ap_low = -half_w
        ap_high = half_w
        b1 = ap_low - inner_gap_neg
        b0 = b1 - outer_gap_neg
        b2 = ap_high + inner_gap_pos
        b3 = b2 + outer_gap_pos
        return torch.cat([b0, b1, b2, b3], dim=1)

    def bsample_from_feat(self, feat: torch.Tensor, width_px: torch.Tensor) -> torch.Tensor:
        """
        Background offsets (B, 4) for given aperture width per row.

        Enforces (relative to aperture edges ``ap_low`` / ``ap_high`` only):

        - b0 < b1 - 1
        - b1 < ap_low - 1
        - b2 > ap_high + 1
        - b3 > b2 + 1
        """
        raw_b = self.bsample_head(feat)
        return self.bsample_from_raw(raw_b, width_px)

    def _bsample_from_profile(
        self,
        x: torch.Tensor,
        width_px: torch.Tensor,
        context: torch.Tensor | None,
    ) -> torch.Tensor:
        raw = self._science_raw(x)
        prof_feat, peak_feat = self._extract_profiles(raw)
        sky_lag = self._sky_row_lag_batch(raw)
        if context is None:
            context = torch.zeros(
                x.size(0),
                self.LABEL_CONTEXT_DIM,
                device=x.device,
                dtype=x.dtype,
            )
        elif context.ndim == 1:
            context = context.unsqueeze(0)
        if context.size(0) == 1 and x.size(0) > 1:
            context = context.expand(x.size(0), -1)
        z = torch.cat([prof_feat, peak_feat, context, sky_lag], dim=1)
        raw_b = self.bsample_profile(z) + self.bsample_context_raw(context)
        return self.bsample_from_raw(raw_b, width_px)

    def forward_bsample_fixed_width(
        self,
        x: torch.Tensor,
        fixed_width_px: float,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = torch.full((x.size(0),), float(fixed_width_px), device=x.device, dtype=x.dtype)
        return self._bsample_from_profile(x, w, context)

    def aperture_from_feat(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Positive ``ap_low`` / ``ap_high`` in pixels below/above center."""
        span = self.ap_edge_max - self.ap_edge_min
        ap_low = self.ap_edge_min + span * torch.sigmoid(self.ap_low_head(feat)).squeeze(1)
        ap_high = self.ap_edge_min + span * torch.sigmoid(self.ap_high_head(feat)).squeeze(1)
        return ap_low, ap_high

    def forward_aperture_fixed_bsample(
        self,
        x: torch.Tensor,
        fixed_width_px: float,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict ``ap_low`` / ``ap_high``; ``b_sample`` comes from frozen Stage 4 ckpt separately."""
        feat = self._fusion_feat(x)
        if context is not None:
            if context.ndim == 1:
                context = context.unsqueeze(0)
            feat = feat + self.bsample_context(context.to(device=feat.device, dtype=feat.dtype))
        return self.aperture_from_feat(feat)

    @staticmethod
    def context_from_row(row, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Scenario scalars for b_sample conditioning (batch size 1).

        Includes signed galaxy separation so left/right band asymmetry can follow
        host side, not a single global template.
        """
        sn_gal = float(row.get("sn_gal_ratio", 1.0) if hasattr(row, "get") else 1.0)
        sn_pos = float(row.get("sn_pos", row.get("center_y", 80.0)) if hasattr(row, "get") else 80.0)
        gal_pos = float(row.get("gal_pos", sn_pos) if hasattr(row, "get") else sn_pos)
        sky = float(row.get("sky_ratio", 1.0) if hasattr(row, "get") else 1.0)
        signed_sep = (gal_pos - sn_pos) / 20.0
        gal_sep = abs(gal_pos - sn_pos) / 20.0
        vec = torch.tensor(
            [
                [
                    np.log10(max(sn_gal, 1e-8)),
                    sn_gal,
                    signed_sep,
                    gal_sep,
                    np.log10(max(sky, 1e-8)),
                ]
            ],
            device=device,
            dtype=dtype,
        )
        return vec

    def forward(self, x):
        feat = self._fusion_feat(x)

        scale = self.y_max - self.y_min
        center_blue = self.y_min + torch.sigmoid(self.head_blue(feat)).squeeze(1) * scale
        center_red = self.y_min + torch.sigmoid(self.head_red(feat)).squeeze(1) * scale

        tb = torch.tanh(self.trace_blue(feat))
        tr = torch.tanh(self.trace_red(feat))
        trace_blue = torch.stack([tb[:, 0] * 2.5, tb[:, 1] * 2.5, tb[:, 2] * 2.0], dim=1)
        trace_red = torch.stack([tr[:, 0] * 2.5, tr[:, 1] * 2.5, tr[:, 2] * 2.0], dim=1)

        # Width in [width_min, width_max] via sigmoid (avoids pinning at an upper softplus clamp).
        span = self.width_max - self.width_min
        width = self.width_min + span * torch.sigmoid(self.width_head(feat)).squeeze(1)

        # Background sample offsets (relative to trace center), enforce ordering:
        # b0 < b1 < 0 < b2 < b3 with minimum gap.
        b_sample = self.bsample_from_feat(feat, width)

        return center_blue, center_red, trace_blue, trace_red, width, b_sample

