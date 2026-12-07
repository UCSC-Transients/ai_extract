import numpy as np
import torch
import torch.nn as nn

from ai_extract.utils.flat_profile import get_collapsed_profile


class Stage2CenterTraceViT(nn.Module):
    """
    Stage 2 model: continue center learning and add trace learning.
    Outputs:
      - center_blue, center_red in pixel units
      - trace coeffs (b,c,d) for blue and red arms
    """

    def __init__(
        self,
        y_min=60.0,
        y_max=100.0,
        embed_dim=128,
        nhead=8,
        num_layers=4,
        ff_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.y_min = float(y_min)
        self.y_max = float(y_max)

        self.pre = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=5, stride=(1, 4), padding=2),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=(2, 2), padding=1),
            nn.GELU(),
        )
        self.patch = nn.Conv2d(48, embed_dim, kernel_size=(8, 15), stride=(8, 15))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 101, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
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

        # Keep center head names to load Stage 1 checkpoint directly.
        self.head_blue = nn.Linear(64, 1)
        self.head_red = nn.Linear(64, 1)

        # New trace heads: predict (b, c, d) for each arm.
        self.trace_blue = nn.Linear(64, 3)
        self.trace_red = nn.Linear(64, 3)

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

    def forward(self, x):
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

        feat = self.fusion(torch.cat([y, prof_feat, peak_feat], dim=1))

        scale = self.y_max - self.y_min
        center_blue = self.y_min + torch.sigmoid(self.head_blue(feat)).squeeze(1) * scale
        center_red = self.y_min + torch.sigmoid(self.head_red(feat)).squeeze(1) * scale

        # Bound traces close to simulator ranges.
        # b,c in [-2.5, 2.5], d in [-2.0, 2.0]
        tb = torch.tanh(self.trace_blue(feat))
        tr = torch.tanh(self.trace_red(feat))
        trace_blue = torch.stack([tb[:, 0] * 2.5, tb[:, 1] * 2.5, tb[:, 2] * 2.0], dim=1)
        trace_red = torch.stack([tr[:, 0] * 2.5, tr[:, 1] * 2.5, tr[:, 2] * 2.0], dim=1)
        return center_blue, center_red, trace_blue, trace_red
