"""Background-regime labels and Stage 4 curriculum sampling."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ai_extract.training.stage4_tough_examples import (
    annotate_labels_df,
    tough_indices_for_dataset,
)

BG_REGIMES = ("easy", "soft", "default", "tough")

# Train mix at epoch milestones (1-based epoch index).
_CURRICULUM_M1 = {"easy": 0.50, "soft": 0.40, "default": 0.10, "tough": 0.00}
_CURRICULUM_M10 = {"easy": 0.10, "soft": 0.10, "default": 0.50, "tough": 0.30}
_CURRICULUM_M15 = {"easy": 0.05, "soft": 0.05, "default": 0.30, "tough": 0.60}

VAL_REGIME_MIX = {r: 0.25 for r in BG_REGIMES}


def _lerp_mix(a: dict[str, float], b: dict[str, float], t: float) -> dict[str, float]:
    t = float(np.clip(t, 0.0, 1.0))
    out = {k: (1.0 - t) * float(a[k]) + t * float(b[k]) for k in BG_REGIMES}
    s = sum(out.values())
    if s <= 0:
        return dict(_CURRICULUM_M15)
    return {k: out[k] / s for k in BG_REGIMES}


def bg_regime_mix_for_epoch(epoch_1based: int, *, total_epochs: int = 20) -> dict[str, float]:
    """
    Piecewise-linear curriculum (epochs 1, 10, 15, then hold through 20).

    epoch_1based is 1-indexed (first training epoch = 1).
    """
    e = max(1, int(epoch_1based))
    if e <= 10:
        t = (e - 1) / 9.0
        return _lerp_mix(_CURRICULUM_M1, _CURRICULUM_M10, t)
    if e <= 15:
        t = (e - 10) / 5.0
        return _lerp_mix(_CURRICULUM_M10, _CURRICULUM_M15, t)
    return dict(_CURRICULUM_M15)


def normalize_bg_regime(value: object) -> str:
    r = str(value).strip().lower() if value is not None and not (isinstance(value, float) and np.isnan(value)) else ""
    if r in BG_REGIMES:
        return r
    return "default"


def annotate_bg_regime_labels(
    labels: pd.DataFrame,
    tough_indices: Iterable[int] | set[int],
) -> pd.DataFrame:
    """
    Set ``bg_regime`` on legacy rows: tough vs default. Preserve existing easy/soft.
    """
    lab = labels.copy()
    if "bg_regime" not in lab.columns:
        lab["bg_regime"] = ""
    tough_set = set(int(i) for i in tough_indices)
    regimes: list[str] = []
    for i in range(len(lab)):
        existing = normalize_bg_regime(lab.iloc[i].get("bg_regime", ""))
        if existing in ("easy", "soft"):
            regimes.append(existing)
        elif i in tough_set:
            regimes.append("tough")
        else:
            regimes.append("default")
    lab["bg_regime"] = regimes
    return lab


def ensure_bg_regime_labels(
    labels_path: str,
    valid_indices: list[int] | None = None,
) -> pd.DataFrame:
    """Return annotated labels in memory; sealed source labels remain immutable."""
    lab = pd.read_csv(labels_path)
    lab = annotate_labels_df(lab)
    indices = list(valid_indices) if valid_indices is not None else list(range(len(lab)))
    summary = tough_indices_for_dataset(lab, indices)
    updated = annotate_bg_regime_labels(lab, summary.indices)
    return updated


def regime_counts_for_indices(labels: pd.DataFrame, indices: list[int]) -> dict[str, int]:
    counts = {r: 0 for r in BG_REGIMES}
    for idx in indices:
        r = normalize_bg_regime(labels.iloc[int(idx)].get("bg_regime", "default"))
        counts[r] = counts.get(r, 0) + 1
    return counts


def train_sampler_weights(
    labels: pd.DataFrame,
    train_indices: list[int],
    mix: dict[str, float],
) -> list[float]:
    """Per-sample weights so regime ``mix[r]`` is targeted under replacement sampling."""
    counts = regime_counts_for_indices(labels, train_indices)
    weights: list[float] = []
    for idx in train_indices:
        r = normalize_bg_regime(labels.iloc[int(idx)].get("bg_regime", "default"))
        frac = float(mix.get(r, 0.0))
        if frac <= 0.0 or counts.get(r, 0) <= 0:
            weights.append(0.0)
        else:
            weights.append(frac / float(counts[r]))
    return weights


def val_sampler_weights(
    labels: pd.DataFrame,
    val_indices: list[int],
    mix: dict[str, float] | None = None,
) -> list[float]:
    """Stratified val weights (default 25% per regime)."""
    mix = mix or VAL_REGIME_MIX
    return train_sampler_weights(labels, val_indices, mix)


def pooled_metrics_by_regime(recs: list[dict], labels: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean gal_loss, bg_hf, band_lo per bg_regime from eval records."""
    buckets: dict[str, list[dict]] = {r: [] for r in BG_REGIMES}
    for rec in recs:
        if rec.get("fail"):
            continue
        idx = int(rec.get("idx", -1))
        if idx < 0 or idx >= len(labels):
            continue
        r = normalize_bg_regime(labels.iloc[idx].get("bg_regime", "default"))
        buckets[r].append(rec)

    out: dict[str, dict[str, float]] = {}
    for r, rows in buckets.items():
        if not rows:
            continue
        out[r] = {
            "n": float(len(rows)),
            "gal_ap_shape_loss": float(
                np.mean([float(x["gal_ap_shape_loss"]) for x in rows if np.isfinite(x.get("gal_ap_shape_loss", np.nan))])
            )
            if any(np.isfinite(x.get("gal_ap_shape_loss", np.nan)) for x in rows)
            else float("nan"),
            "bg_hf_roughness": float(
                np.mean([float(x["bg_hf_roughness"]) for x in rows if np.isfinite(x.get("bg_hf_roughness", np.nan))])
            )
            if any(np.isfinite(x.get("bg_hf_roughness", np.nan)) for x in rows)
            else float("nan"),
            "band_lo_px": float(
                np.mean([float(x["band_lo_px"]) for x in rows if np.isfinite(x.get("band_lo_px", np.nan))])
            )
            if any(np.isfinite(x.get("band_lo_px", np.nan)) for x in rows)
            else float("nan"),
        }
    return out
