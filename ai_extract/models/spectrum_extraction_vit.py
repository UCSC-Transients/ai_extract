"""
Unified spectrograph extraction model: full-res profiles, peak tokens, all heads.

Designed for simultaneous training of center, trace, aperture width, and background
sample positions. Inference uses only the 2D frame (no sn_pos / gal_pos).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_extract.models.shared.peak_tokens import PeakTokenBatch, PeakTokenEncoder, extract_peak_tokens_batch
from ai_extract.models.shared.profile_encoder import ProfileEncoder1d, build_arm_profiles
from ai_extract.training.center_algorithms import fuse_center_prediction, predict_paired_prominence
from ai_extract.training.image_profiles import arm_science_channel
@dataclass
class ExtractionOutput:
    center_blue: torch.Tensor
    center_red: torch.Tensor
    center_peaks: torch.Tensor  # primary center prediction (peak-weighted y)
    center_pred: torch.Tensor  # learned arm-average center
    center_classical: torch.Tensor
    trace_blue: torch.Tensor
    trace_red: torch.Tensor
    width_pix: torch.Tensor
    b_sample: torch.Tensor
    ap_low_blue: torch.Tensor
    ap_high_blue: torch.Tensor
    ap_low_red: torch.Tensor
    ap_high_red: torch.Tensor
    peak_logits: torch.Tensor
    peak_y_norm: torch.Tensor
    peak_width: torch.Tensor
    peak_valid: torch.Tensor
    peak_confidence: torch.Tensor
    profile_map: torch.Tensor


class SpectrumExtractionViT(nn.Module):
    def __init__(
        self,
        y_min: float = 60.0,
        y_max: float = 100.0,
        width_min: float = 1.5,
        width_max: float = 16.0,
        ny: int = 160,
        n_peaks: int = 3,
        embed_dim: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.width_min = float(width_min)
        self.width_max = float(width_max)
        self.ny = ny
        self.n_peaks_per_arm = n_peaks
        self.n_peak_tokens = n_peaks * 2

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

        # Legacy pooled profile stack (checkpoint-compatible with stage1_v2_arch).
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
        self.profile_encoder = ProfileEncoder1d(in_channels=12, hidden=32, out_dim=32, ny=ny)
        self.peak_encoder = PeakTokenEncoder(n_peaks=self.n_peak_tokens, token_dim=32)
        self.peak_fc = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Dropout(0.1))
        # Coarse y from sky-subtracted profile argmax in label range (image-derived only).
        self.profile_hint_fc = nn.Sequential(nn.Linear(2, 8), nn.GELU())

        fusion_in = embed_dim + 96 + 32 + 32 + 8
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
        )

        self.head_blue = nn.Linear(64, 1)
        self.head_red = nn.Linear(64, 1)
        self.trace_blue = nn.Linear(64, 3)
        self.trace_red = nn.Linear(64, 3)
        self.width_head = nn.Linear(64, 1)
        self.bsample_head = nn.Linear(64, 4)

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

    def _build_profiles(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        width = x.size(-1)
        blue = build_arm_profiles(
            x, (1, 2), width, self._wavelength_ranges, self._normalize_profile, science_channel=0
        )
        red = build_arm_profiles(
            x, (5, 6), width, self._wavelength_ranges, self._normalize_profile, science_channel=4
        )
        profiles = torch.cat([blue, red], dim=1)
        # Flat profiles (ch0 of each arm stack) — same measurement as classical center path.
        return profiles, blue[:, 0], red[:, 0]

    def _profile_hint_tensor(self, prof_blue: torch.Tensor, prof_red: torch.Tensor) -> torch.Tensor:
        """Argmax residual y in [y_min, y_max] per arm — no chip-center or Gaussian priors."""
        hints = []
        y0 = int(self.y_min)
        y1 = int(self.y_max)
        for prof in (prof_blue, prof_red):
            cont = torch.quantile(prof, 0.2, dim=-1, keepdim=True)
            res = prof - cont
            sl = res[:, y0 : y1 + 1]
            idx = sl.argmax(dim=-1) + y0
            hints.append(idx.float() / float(max(self.ny - 1, 1)))
        return torch.stack(hints, dim=1)

    def _decode_traces(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tb = torch.tanh(self.trace_blue(feat))
        tr = torch.tanh(self.trace_red(feat))
        trace_blue = torch.stack([tb[:, 0] * 2.5, tb[:, 1] * 2.5, tb[:, 2] * 2.0], dim=1)
        trace_red = torch.stack([tr[:, 0] * 2.5, tr[:, 1] * 2.5, tr[:, 2] * 2.0], dim=1)
        return trace_blue, trace_red

    def _decode_b_sample(self, feat: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        raw_b = self.bsample_head(feat)
        half_w = 0.5 * width.view(-1, 1)
        gap = (half_w + 1.0) + F.softplus(raw_b[:, 0:1])
        neg_outer = 8.0 + 12.0 * torch.sigmoid(raw_b[:, 1:2])
        pos_outer = 8.0 + 12.0 * torch.sigmoid(raw_b[:, 2:3])
        extra = 2.0 + 2.0 * torch.sigmoid(raw_b[:, 3:4])
        b0 = -(gap + neg_outer)
        b1 = -gap
        b2 = gap
        b3 = gap + pos_outer + extra
        return torch.cat([b0, b1, b2, b3], dim=1)

    def forward(self, x: torch.Tensor) -> ExtractionOutput:
        profiles, prof_blue_full, prof_red_full = self._build_profiles(x)
        profile_map, prof_feat_full = self.profile_encoder(profiles)
        prof_feat = self.profile_fc(self.profile_conv(profiles))

        peaks = extract_peak_tokens_batch(
            prof_blue_full, prof_red_full, k=self.n_peaks_per_arm, use_torch=False
        )
        peaks = PeakTokenBatch(
            y_norm=peaks.y_norm.to(x.device),
            prominence=peaks.prominence.to(x.device),
            width=peaks.width.to(x.device),
            fwhm_pix=peaks.fwhm_pix.to(x.device),
            strength=peaks.strength.to(x.device),
            valley_depth=peaks.valley_depth.to(x.device),
            local_snr=peaks.local_snr.to(x.device),
            rel_brightness=peaks.rel_brightness.to(x.device),
            arm_id=peaks.arm_id.to(x.device),
            valid=peaks.valid.to(x.device) if peaks.valid is not None else None,
        )
        peak_emb, peak_logits = self.peak_encoder(peaks)
        peak_feat = self.peak_fc(peak_emb)
        hint_feat = self.profile_hint_fc(self._profile_hint_tensor(prof_blue_full, prof_red_full))

        w_peak = torch.softmax(peak_logits, dim=-1)
        peak_confidence = w_peak.max(dim=1).values
        y_px_tokens = peaks.y_norm * float(self.ny - 1)
        center_peaks = (w_peak * y_px_tokens).sum(dim=1)
        has_valid = peaks.valid.any(dim=1) if peaks.valid is not None else torch.ones(
            x.size(0), dtype=torch.bool, device=x.device
        )

        pre_in = torch.cat([x[:, 0:3], x[:, 4:7]], dim=1)
        y = self.pre(pre_in)
        y = self.patch(y).flatten(2).transpose(1, 2)
        b = y.size(0)
        cls = self.cls_token.expand(b, -1, -1)
        y = torch.cat([cls, y], dim=1) + self.pos_embed
        y = self.norm(self.encoder(y)[:, 0])

        feat = self.fusion(
            torch.cat([y, prof_feat, prof_feat_full, peak_feat, hint_feat], dim=1)
        )
        scale = self.y_max - self.y_min
        center_blue = self.y_min + torch.sigmoid(self.head_blue(feat)).squeeze(1) * scale
        center_red = self.y_min + torch.sigmoid(self.head_red(feat)).squeeze(1) * scale
        reg_mid = 0.5 * (center_blue + center_red)
        centers_cls: list[float] = []
        for i in range(x.size(0)):
            bc = arm_science_channel(x[i], "blue")
            rc = arm_science_channel(x[i], "red")
            centers_cls.append(
                predict_paired_prominence(bc, rc)
            )
        center_classical = torch.tensor(centers_cls, device=x.device, dtype=x.dtype)
        # Learned deployment output; classical center is reported separately.
        center_pred = reg_mid
        _ = has_valid, peak_confidence, fuse_center_prediction

        trace_blue, trace_red = self._decode_traces(feat)
        span_w = self.width_max - self.width_min
        width_pix = self.width_min + span_w * torch.sigmoid(self.width_head(feat)).squeeze(1)
        b_sample = self._decode_b_sample(feat, width_pix)

        half = 0.5 * width_pix
        ap_low_blue = center_blue - half
        ap_high_blue = center_blue + half
        ap_low_red = center_red - half
        ap_high_red = center_red + half

        return ExtractionOutput(
            center_blue=center_blue,
            center_red=center_red,
            center_peaks=center_peaks,
            center_pred=center_pred,
            center_classical=center_classical,
            peak_confidence=peak_confidence,
            trace_blue=trace_blue,
            trace_red=trace_red,
            width_pix=width_pix,
            b_sample=b_sample,
            ap_low_blue=ap_low_blue,
            ap_high_blue=ap_high_blue,
            ap_low_red=ap_low_red,
            ap_high_red=ap_high_red,
            peak_logits=peak_logits,
            peak_y_norm=peaks.y_norm,
            peak_width=peaks.width,
            peak_valid=peaks.valid if peaks.valid is not None else torch.ones_like(peaks.y_norm, dtype=torch.bool),
            profile_map=profile_map,
        )
