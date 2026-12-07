"""Morphological peak tokens (position, prominence, width) — no Gaussian fit."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from ai_extract.training.peak_morphology import find_peaks_host_aware


@dataclass
class PeakTokenBatch:
    """Per-batch peak structure for blue+red arms."""

    y_norm: torch.Tensor  # [B, n_peaks]
    prominence: torch.Tensor
    width: torch.Tensor  # scipy find_peaks width (samples)
    fwhm_pix: torch.Tensor
    strength: torch.Tensor
    valley_depth: torch.Tensor
    local_snr: torch.Tensor
    rel_brightness: torch.Tensor
    arm_id: torch.Tensor  # 0=blue, 1=red
    valid: torch.Tensor | None = None  # [B, n_peaks] — False for padded slots


def _tokens_from_profile(profile: np.ndarray, arm_id: int, k: int = 3) -> list[dict]:
    measured = find_peaks_host_aware(profile, arm_id=arm_id, k=k)
    tokens: list[dict] = []
    denom = float(max(len(profile) - 1, 1))
    for m in measured:
        tokens.append(
            {
                "y_norm": m.y_norm,
                "prominence": m.prominence,
                "width": m.scipy_width / denom,
                "fwhm_pix": m.fwhm_pix / denom,
                "strength": m.sharpness,
                "valley_depth": m.valley_depth,
                "local_snr": m.local_snr,
                "rel_brightness": m.rel_brightness,
                "arm_id": float(arm_id),
            }
        )
    while len(tokens) < k:
        tokens.append(
            {
                "y_norm": 0.0,
                "prominence": 0.0,
                "width": 0.0,
                "fwhm_pix": 0.0,
                "strength": 0.0,
                "valley_depth": 0.0,
                "local_snr": 0.0,
                "rel_brightness": 0.0,
                "arm_id": float(arm_id),
            }
        )
    return tokens


def extract_peak_tokens_torch(
    profiles_blue: torch.Tensor,
    profiles_red: torch.Tensor,
    *,
    k: int = 3,
) -> PeakTokenBatch:
    """Differentiable-friendly peak features from 1D profiles [B, ny]."""
    tokens = []
    ny = profiles_blue.size(-1)
    denom = float(max(ny - 1, 1))
    for prof in (profiles_blue, profiles_red):
        cont = torch.quantile(prof, 0.2, dim=-1, keepdim=True)
        res = prof - cont
        vals, idxs = torch.topk(res, k=k, dim=-1)
        widths = torch.full_like(vals, 1.0 / denom)
        sharp = vals / widths.clamp_min(1e-3)
        arm = 0.0 if prof is profiles_blue else 1.0
        y_norm = idxs.float() / denom
        for i in range(k):
            tokens.append(
                torch.stack(
                    [
                        y_norm[:, i],
                        torch.tanh(vals[:, i]),
                        widths[:, i],
                        torch.tanh(sharp[:, i]),
                        torch.full_like(y_norm[:, i], arm),
                    ],
                    dim=-1,
                )
            )
    stacked = torch.stack(tokens, dim=1)
    valid = stacked[:, :, 1].abs() > 1e-4
    return PeakTokenBatch(
        y_norm=stacked[:, :, 0],
        prominence=stacked[:, :, 1],
        width=stacked[:, :, 2],
        fwhm_pix=torch.full_like(stacked[:, :, 2], 1.0 / denom),
        strength=stacked[:, :, 3],
        valley_depth=torch.zeros_like(stacked[:, :, 0]),
        local_snr=stacked[:, :, 1],
        rel_brightness=stacked[:, :, 1],
        arm_id=stacked[:, :, 4],
        valid=valid,
    )


def extract_peak_tokens_batch(
    profiles_blue: torch.Tensor,
    profiles_red: torch.Tensor,
    *,
    k: int = 3,
    use_torch: bool = True,
) -> PeakTokenBatch:
    if use_torch:
        return extract_peak_tokens_torch(profiles_blue, profiles_red, k=k)
    """
    profiles_*: [B, ny] numpy-convertible 1D profiles (full band, index 0 of 6 ch per arm).
    Returns flattened [B, 2*k] tokens (blue then red).
    """
    b = profiles_blue.size(0)
    ny = profiles_blue.size(-1)
    rows: list[dict] = []
    for i in range(b):
        pb = profiles_blue[i].detach().cpu().numpy()
        pr = profiles_red[i].detach().cpu().numpy()
        rows.extend(_tokens_from_profile(pb, arm_id=0, k=k))
        rows.extend(_tokens_from_profile(pr, arm_id=1, k=k))

    def col(key: str) -> torch.Tensor:
        return torch.tensor([r[key] for r in rows], dtype=torch.float32).view(b, 2 * k)

    prom = col("prominence")
    return PeakTokenBatch(
        y_norm=col("y_norm"),
        prominence=prom,
        width=col("width"),
        fwhm_pix=col("fwhm_pix"),
        strength=col("strength"),
        valley_depth=col("valley_depth"),
        local_snr=col("local_snr"),
        rel_brightness=col("rel_brightness"),
        arm_id=col("arm_id"),
        valid=prom.abs() > 1e-4,
    )


_TOKEN_FEATS = 9


class PeakTokenEncoder(nn.Module):
    """Encode peak tokens and score which peak should host the SN trace."""

    def __init__(self, n_peaks: int = 6, token_dim: int = 32, n_layers: int = 1):
        super().__init__()
        self.n_peaks = n_peaks
        self.embed = nn.Linear(_TOKEN_FEATS, token_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.score = nn.Linear(token_dim, 1)

    def forward(self, peaks: PeakTokenBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        peak_feat : [B, token_dim] — pooled token embedding
        peak_logits : [B, n_peaks]
        """
        fwhm = getattr(peaks, "fwhm_pix", peaks.width)
        tok = torch.stack(
            [
                peaks.y_norm,
                torch.tanh(peaks.prominence),
                peaks.width,
                fwhm,
                torch.tanh(peaks.strength),
                torch.tanh(getattr(peaks, "valley_depth", peaks.strength * 0)),
                torch.tanh(getattr(peaks, "local_snr", peaks.prominence)),
                torch.tanh(getattr(peaks, "rel_brightness", peaks.prominence)),
                peaks.arm_id,
            ],
            dim=-1,
        )
        h = self.embed(tok)
        h = self.encoder(h)
        logits = self.score(h).squeeze(-1)
        w_ref = 0.02
        narrow_bonus = torch.log((w_ref / fwhm.clamp_min(1e-3)) + 1e-6)
        logits = logits + 0.5 * narrow_bonus + 0.25 * peaks.strength
        if peaks.valid is not None:
            logits = logits.masked_fill(~peaks.valid, -1e4)
        w = torch.softmax(logits, dim=-1)
        peak_feat = (h * w.unsqueeze(-1)).sum(dim=1)
        return peak_feat, logits
