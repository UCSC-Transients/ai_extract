"""Stage 1 center predictors for algorithm competition (2D image in → y out)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import find_peaks

from ai_extract.models.shared.paired_peaks import (
    match_arm_peaks,
    peaks_from_profiles,
    pick_pair_center,
    pick_single_arm_peak,
)
from ai_extract.training.peak_morphology import morphology_score_at_y, residual_profile
from ai_extract.training.spatial_profile import collapse_spatial_profile_2d
from ai_extract.training.stage1_bounds import (
    SEARCH_EDGE_GUARD_PX,
    SEARCH_Y_HI,
    SEARCH_Y_LO,
    is_search_band_edge,
    search_band_interior_bounds,
)
from ai_extract.utils.profile_analysis import get_collapsed_profile
from ai_extract.utils.flat_profile import pick_search_band_y

PredictFn = Callable[[np.ndarray, np.ndarray], float]


@dataclass
class AlgorithmSpec:
    name: str
    predict: PredictFn
    needs_model: bool = False
    resource_weight: float = 1.0  # relative cost vs profile_argmax


def _profiles(blue_ch0: np.ndarray, red_ch0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if blue_ch0.ndim == 1:
        return blue_ch0.astype(np.float64), red_ch0.astype(np.float64)
    return get_collapsed_profile(blue_ch0, already_column_skysub=True), get_collapsed_profile(
        red_ch0, already_column_skysub=True
    )


def _argmax_y(
    profile: np.ndarray,
    y_lo: int | float = SEARCH_Y_LO,
    y_hi: int | float = SEARCH_Y_HI,
    *,
    edge_guard: float = SEARCH_EDGE_GUARD_PX,
) -> float:
    """
    Argmax residual in search band; if peak sits on band edge, use interior argmax.

    Host-dominated ramps often peak at y=65 or y=95; interior fallback avoids that artifact.
    """
    y_lo, y_hi = int(y_lo), int(y_hi)
    residual, _ = residual_profile(profile)
    sl = residual[y_lo : y_hi + 1]
    if sl.size == 0:
        return float(0.5 * (y_lo + y_hi))
    peak_outer = int(np.argmax(sl)) + y_lo
    if not is_search_band_edge(float(peak_outer), edge_guard):
        return float(peak_outer)
    inner_lo, inner_hi = search_band_interior_bounds(edge_guard)
    ili, ihi = int(inner_lo), int(inner_hi)
    sl_in = residual[ili : ihi + 1]
    if sl_in.size == 0:
        return float(peak_outer)
    _, noise = residual_profile(profile)
    peaks_in, props_in = find_peaks(sl_in, prominence=max(noise * 2.0, 1e-6), width=1.0)
    if len(peaks_in) > 0:
        prom = props_in.get("prominences", np.zeros(len(peaks_in)))
        best = int(peaks_in[int(np.argmax(prom))])
        return float(best + ili)
    return float(int(np.argmax(sl_in)) + ili)


def _profile_penalty(profile: np.ndarray, y: float, y_lo: int = 65, y_hi: int = 95) -> float:
    residual, _ = residual_profile(profile)
    sl = residual[y_lo : y_hi + 1].astype(np.float64)
    if sl.size < 2:
        return 0.0
    lo = y_lo
    yi = int(np.clip(round(y) - lo, 0, len(sl) - 1))
    vmin, vmax = float(sl.min()), float(sl.max())
    norm = (sl - vmin) / (vmax - vmin + 1e-6)
    val = float(norm[yi])
    return float(max(0.4 - val, 0.0) ** 2)


# --- Image-only classical predictors ---


def predict_argmax_blue(blue: np.ndarray, red: np.ndarray) -> float:
    pb, _ = _profiles(blue, red)
    return _argmax_y(pb)


def predict_argmax_red(blue: np.ndarray, red: np.ndarray) -> float:
    _, pr = _profiles(blue, red)
    return _argmax_y(pr)


def predict_argmax_mean(blue: np.ndarray, red: np.ndarray) -> float:
    pb, pr = _profiles(blue, red)
    return 0.5 * (_argmax_y(pb) + _argmax_y(pr))


def predict_argmax_detrend_mean(blue: np.ndarray, red: np.ndarray) -> float:
    """Argmax on linearly detrended search band — recovers interior SN on host slopes."""
    from ai_extract.training.peak_morphology import _detrend_search_band

    pb, pr = _profiles(blue, red)
    yb = _argmax_y(_detrend_search_band(pb))
    yr = _argmax_y(_detrend_search_band(pr))
    return 0.5 * (yb + yr)


def predict_narrowest_blue(blue: np.ndarray, red: np.ndarray) -> float:
    pb, _ = _profiles(blue, red)
    peaks, _ = peaks_from_profiles(pb, pb, k=4)
    y = pick_single_arm_peak(peaks, mode="narrowest")
    return y if y is not None else _argmax_y(pb)


def predict_narrowest_red(blue: np.ndarray, red: np.ndarray) -> float:
    _, pr = _profiles(blue, red)
    _, peaks_r = peaks_from_profiles(pr, pr, k=4)
    y = pick_single_arm_peak(peaks_r, mode="narrowest")
    return y if y is not None else _argmax_y(pr)


def _peaks_and_pairs(blue: np.ndarray, red: np.ndarray, k: int = 6):
    pb, pr = _profiles(blue, red)
    peaks_b, peaks_r = peaks_from_profiles(pb, pr, k=k)
    pairs = match_arm_peaks(peaks_b, peaks_r)
    return pb, pr, peaks_b, peaks_r, pairs


def predict_paired_narrowest(blue: np.ndarray, red: np.ndarray) -> float:
    pb, pr, peaks_b, peaks_r, pairs = _peaks_and_pairs(blue, red)
    y = pick_pair_center(pairs, mode="classical")
    if y is not None:
        return y
    yb = pick_single_arm_peak(peaks_b, mode="narrowest")
    yr = pick_single_arm_peak(peaks_r, mode="narrowest")
    if yb is not None and yr is not None:
        return 0.5 * (yb + yr)
    return predict_argmax_mean(blue, red)


def _host_sn_override(
    peaks_b: list,
    peaks_r: list,
    pairs: list,
    paired_y: float,
    *,
    low_pair_y: float = 75.0,
    high_sn_y: float = 78.0,
    max_pair_fwhm: float = 4.5,
) -> float | None:
    """
    Prefer interior SN shoulder when the chosen pair is an ultra-narrow low-y spike.

    Skips override when the matched pair has reasonable width (wide-sep SN at low y).
    """
    if paired_y >= low_pair_y:
        return None
    pair = min(pairs, key=lambda p: abs(p.y_mean - paired_y)) if pairs else None
    if pair is not None:
        mean_fwhm = 0.5 * (pair.blue.fwhm_pix + pair.red.fwhm_pix)
        if mean_fwhm >= max_pair_fwhm:
            return None
    hi_b = [p for p in peaks_b if p.y_px >= high_sn_y and not is_search_band_edge(p.y_px)]
    if not hi_b:
        return None
    best_b = max(hi_b, key=lambda p: p.local_snr)
    hi_r = [p for p in peaks_r if p.y_px >= high_sn_y and not is_search_band_edge(p.y_px)]
    if hi_r:
        best_r = max(hi_r, key=lambda p: p.local_snr)
        if abs(best_b.y_px - best_r.y_px) <= 12.0:
            return 0.5 * (best_b.y_px + best_r.y_px)
    return float(best_b.y_px)


def _pick_among_separated_pairs(
    blue: np.ndarray,
    red: np.ndarray,
    pairs: list,
    argmax_y: float,
) -> float | None:
    """Two+ interior pairs far apart: morphology pick among pair centers (SN vs host)."""
    from ai_extract.training.stage1_bounds import SEARCH_Y_HI, SEARCH_Y_LO

    in_win = [
        p
        for p in pairs
        if SEARCH_Y_LO <= p.y_mean <= SEARCH_Y_HI and not is_search_band_edge(p.y_mean)
    ]
    if len(in_win) < 2:
        return None
    ys = sorted({float(p.y_mean) for p in in_win})
    if ys[-1] - ys[0] < 8.0:
        return None
    from ai_extract.models.shared.paired_peaks import (
        _is_artifact_pair,
        _is_spurious_narrow_pair,
        _pair_mean_fwhm,
    )

    pool = [p for p in in_win if not _is_artifact_pair(p)]
    if argmax_y is not None:
        filtered = [p for p in pool if not _is_spurious_narrow_pair(p, argmax_y)]
        pool = filtered if filtered else pool
    if len(pool) >= 2:
        narrow = min(pool, key=_pair_mean_fwhm)
        wide = max(pool, key=_pair_mean_fwhm)
        if _pair_mean_fwhm(wide) - _pair_mean_fwhm(narrow) >= 3.0:
            return float(narrow.y_mean)
    y = pick_pair_center(pool, mode="robust", argmax_hint=argmax_y)
    if y is not None and not is_search_band_edge(y):
        return y
    return None


def predict_paired_prominence(blue: np.ndarray, red: np.ndarray) -> float:
    pb, pr, peaks_b, peaks_r, pairs = _peaks_and_pairs(blue, red)
    argmax_y = predict_argmax_mean(blue, red)
    search_y_blue = pick_search_band_y(pb)
    search_y_red = pick_search_band_y(pr)

    separated = _pick_among_separated_pairs(blue, red, pairs, argmax_y)
    if separated is not None:
        return separated

    y = pick_pair_center(pairs, mode="prominence", argmax_hint=argmax_y)
    if y is not None and not is_search_band_edge(y):
        override = _host_sn_override(peaks_b, peaks_r, pairs, y)
        if override is not None:
            return override
        return y

    cands = _candidate_list(
        argmax_y,
        None,
        peaks_b,
        peaks_r,
        search_y_blue=search_y_blue,
        search_y_red=search_y_red,
    )
    cands = [c for c in cands if not is_search_band_edge(c)]
    if cands:
        pick = _morphology_pick(blue, red, cands)
        if not is_search_band_edge(pick):
            return pick
    detrend_y = predict_argmax_detrend_mean(blue, red)
    if not is_search_band_edge(detrend_y):
        return detrend_y
    return argmax_y


def predict_paired_robust(blue: np.ndarray, red: np.ndarray) -> float:
    pb, pr, peaks_b, peaks_r, pairs = _peaks_and_pairs(blue, red)
    y = pick_pair_center(pairs, mode="robust")
    if y is not None:
        return y
    yb = pick_single_arm_peak(peaks_b, mode="narrowest")
    yr = pick_single_arm_peak(peaks_r, mode="narrowest")
    if yb is not None and yr is not None:
        return 0.5 * (yb + yr)
    return predict_argmax_mean(blue, red)


def _morphology_pick(blue: np.ndarray, red: np.ndarray, candidates: list[float]) -> float:
    pb, pr = _profiles(blue, red)
    uniq = list({float(c) for c in candidates})
    return max(uniq, key=lambda y: morphology_score_at_y(pb, pr, y))


def _candidate_list(
    argmax_y: float,
    paired_y: float | None,
    peaks_b: list,
    peaks_r: list,
    *,
    search_y_blue: float | None = None,
    search_y_red: float | None = None,
) -> list[float]:
    cands = [argmax_y]
    if paired_y is not None:
        cands.append(paired_y)
    if search_y_blue is not None:
        cands.append(search_y_blue)
    if search_y_red is not None:
        cands.append(search_y_red)
    for p in peaks_b[:4]:
        cands.append(float(p.y_px))
    for p in peaks_r[:4]:
        cands.append(float(p.y_px))
    in_band = [
        c
        for c in cands
        if SEARCH_Y_LO <= c <= SEARCH_Y_HI and not is_search_band_edge(c)
    ]
    return in_band if in_band else [argmax_y]


def fuse_center_prediction(
    classical: float,
    center_peaks: float,
    reg_mid: float,
    peak_confidence: float,
) -> float:
    """Deploy-time fusion: trust peak head when classical is likely wrong."""
    if peak_confidence >= 0.40:
        return center_peaks
    if abs(classical - center_peaks) >= 8.0 and peak_confidence >= 0.26:
        return center_peaks
    if abs(classical - reg_mid) >= 12.0 and abs(center_peaks - reg_mid) < 8.0:
        return center_peaks
    return classical


def is_broad_plateau(pairs: list) -> bool:
    if len(pairs) != 1:
        return False
    p = pairs[0]
    return 0.5 * (p.blue.fwhm_pix + p.red.fwhm_pix) > 30.0


def predict_classical_center(
    blue: np.ndarray,
    red: np.ndarray,
    *,
    disagree_px: float = 12.0,
    fallback_y: float | None = None,
) -> float:
    """
    Production classical center: paired robust peaks + morphology fusion.
    Fixes host-bright penalty_fusion failure when paired peak is correct.
    """
    pb, pr, peaks_b, peaks_r, pairs = _peaks_and_pairs(blue, red)
    search_y_blue = pick_search_band_y(pb)
    search_y_red = pick_search_band_y(pr)
    if is_broad_plateau(pairs) and fallback_y is not None:
        paired_plateau = pairs[0].y_mean
        if abs(paired_plateau - float(fallback_y)) > 12.0:
            return float(fallback_y)

    argmax_y = predict_argmax_mean(blue, red)
    paired_y = pick_pair_center(pairs, mode="classical", argmax_hint=argmax_y)
    search_mid = 0.5 * (search_y_blue + search_y_red)
    if paired_y is not None and abs(paired_y - search_mid) > 8.0:
        paired_y = None
    if paired_y is not None and abs(paired_y - argmax_y) >= disagree_px:
        paired_y = None

    cands = _candidate_list(
        argmax_y,
        paired_y,
        peaks_b,
        peaks_r,
        search_y_blue=search_y_blue,
        search_y_red=search_y_red,
    )
    if paired_y is None:
        cands.extend(
            [
                predict_narrowest_blue(blue, red),
                predict_narrowest_red(blue, red),
            ]
        )
        cands = [
            c
            for c in cands
            if SEARCH_Y_LO <= c <= SEARCH_Y_HI and not is_search_band_edge(c)
        ]
        if not cands:
            cands = [argmax_y]
        return _morphology_pick(blue, red, cands)

    if abs(paired_y - argmax_y) < 1.5:
        return float(paired_y)

    if abs(paired_y - argmax_y) >= disagree_px:
        return _morphology_pick(blue, red, cands)

    return _morphology_pick(blue, red, cands)


def predict_penalty_fusion(blue: np.ndarray, red: np.ndarray) -> float:
    """Legacy; prefer predict_classical_center."""
    return predict_classical_center(blue, red)


def build_classical_specs() -> list[AlgorithmSpec]:
    return [
        AlgorithmSpec("argmax_mean", predict_argmax_mean, resource_weight=1.0),
        AlgorithmSpec("argmax_blue", predict_argmax_blue, resource_weight=1.0),
        AlgorithmSpec("argmax_red", predict_argmax_red, resource_weight=1.0),
        AlgorithmSpec("narrowest_blue", predict_narrowest_blue, resource_weight=1.2),
        AlgorithmSpec("narrowest_red", predict_narrowest_red, resource_weight=1.2),
        AlgorithmSpec("paired_narrowest", predict_paired_narrowest, resource_weight=1.5),
        AlgorithmSpec("paired_robust", predict_paired_robust, resource_weight=1.5),
        AlgorithmSpec("paired_prominence", predict_paired_prominence, resource_weight=1.5),
        AlgorithmSpec("classical_center", predict_classical_center, resource_weight=2.0),
        AlgorithmSpec("penalty_fusion", predict_penalty_fusion, resource_weight=2.0),
    ]


# --- Model-based predictors ---


@dataclass
class ModelPredictor:
    model: nn.Module
    device: torch.device
    y_min: float = 60.0
    y_max: float = 100.0

    def _forward(self, blue: np.ndarray, red: np.ndarray):
        from ai_extract.training.stage1_trainer import prepare_inputs

        bt = torch.from_numpy(blue).float()
        rt = torch.from_numpy(red).float()
        if bt.ndim == 2:
            bt = bt.unsqueeze(0)
            rt = rt.unsqueeze(0)
        if bt.ndim == 3:
            bt = bt.unsqueeze(0)
            rt = rt.unsqueeze(0)
        inp = prepare_inputs(bt, rt, False).to(self.device)
        with torch.no_grad():
            return self.model(inp)

    def predict_reg_mid(self, blue: np.ndarray, red: np.ndarray) -> float:
        out = self._forward(blue, red)
        return float(0.5 * (out.center_blue.item() + out.center_red.item()))

    def predict_reg_blue(self, blue: np.ndarray, red: np.ndarray) -> float:
        return float(self._forward(blue, red).center_blue.item())

    def predict_reg_red(self, blue: np.ndarray, red: np.ndarray) -> float:
        return float(self._forward(blue, red).center_red.item())

    def predict_peak_softmax(self, blue: np.ndarray, red: np.ndarray) -> float:
        return float(self._forward(blue, red).center_peaks.item())

    def predict_y_logits(self, blue: np.ndarray, red: np.ndarray) -> float:
        out = self._forward(blue, red)
        if not hasattr(out, "center_y_logits"):
            raise AttributeError("model has no center_y_logits head")
        logits = out.center_y_logits
        idx = int(logits.argmax(dim=-1).item())
        return float(self.y_min + idx)


def build_model_specs(mp: ModelPredictor) -> list[AlgorithmSpec]:
    specs = [
        AlgorithmSpec("model_reg_mid", mp.predict_reg_mid, needs_model=True, resource_weight=10.0),
        AlgorithmSpec("model_reg_blue", mp.predict_reg_blue, needs_model=True, resource_weight=10.0),
        AlgorithmSpec("model_reg_red", mp.predict_reg_red, needs_model=True, resource_weight=10.0),
        AlgorithmSpec("model_peak_softmax", mp.predict_peak_softmax, needs_model=True, resource_weight=10.0),
    ]
    return specs


def combine_specs(
    preds: dict[str, float],
    names: list[str],
    mode: str,
    blue: np.ndarray,
    red: np.ndarray,
) -> float:
    vals = [preds[n] for n in names if n in preds]
    if not vals:
        return preds.get("argmax_mean", 80.0)
    if mode == "median":
        return float(np.median(vals))
    if mode == "mean":
        return float(np.mean(vals))
    if mode == "penalty_pick":
        return _morphology_pick(blue, red, vals)
    if mode == "classical":
        return predict_classical_center(blue, red)
    return vals[0]


def build_combination_specs(classical_names: list[str]) -> list[AlgorithmSpec]:
    combos: list[tuple[str, list[str], str]] = [
        ("combo_reg_peak", ["model_reg_mid", "model_peak_softmax"], "median"),
        ("combo_reg_paired", ["model_reg_mid", "paired_narrowest"], "median"),
        ("combo_reg_paired_penalty", ["model_reg_mid", "paired_narrowest", "penalty_fusion"], "penalty_pick"),
        ("combo_classical_penalty", ["paired_narrowest", "penalty_fusion"], "penalty_pick"),
        ("combo_all_median", ["model_reg_mid", "paired_narrowest", "argmax_mean"], "median"),
    ]
    # Combinations resolved at competition time when preds dict is filled
    out: list[AlgorithmSpec] = []

    def _make(combo_name: str, parts: list[str], mode: str) -> AlgorithmSpec:
        def predict(blue: np.ndarray, red: np.ndarray, _p=parts, _m=mode) -> float:
            raise RuntimeError("combo resolved in competition runner")

        return AlgorithmSpec(combo_name, predict, resource_weight=12.0)

    for name, parts, mode in combos:
        out.append(_make(name, parts, mode))
    return out


@dataclass
class CombinationDef:
    name: str
    parts: list[str]
    mode: str


DEFAULT_COMBINATIONS: list[CombinationDef] = [
    CombinationDef("combo_reg_peak", ["model_reg_mid", "model_peak_softmax"], "median"),
    CombinationDef("combo_reg_paired", ["model_reg_mid", "paired_narrowest"], "median"),
    CombinationDef(
        "combo_reg_paired_penalty",
        ["model_reg_mid", "paired_narrowest", "penalty_fusion"],
        "penalty_pick",
    ),
    CombinationDef("combo_classical_penalty", ["paired_narrowest", "penalty_fusion"], "penalty_pick"),
    CombinationDef("classical_center", [], "classical"),
    CombinationDef("combo_classical_reg", ["classical_center", "model_reg_mid"], "median"),
    CombinationDef(
        "combo_all_median",
        ["model_reg_mid", "paired_narrowest", "argmax_mean"],
        "median",
    ),
]
