"""Blue–red peak matching and pair-level morphology (image-derived only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai_extract.training.peak_morphology import PeakMeasurement, find_peaks_host_aware
from ai_extract.training.stage1_bounds import is_search_band_edge


@dataclass
class MatchedPeakPair:
    y_blue: float
    y_red: float
    y_mean: float
    dy: float
    sep_consistency: float
    blue: PeakMeasurement
    red: PeakMeasurement
    score_narrow: float
    score_prom: float


def match_arm_peaks(
    peaks_blue: list[PeakMeasurement],
    peaks_red: list[PeakMeasurement],
    *,
    dy_match: float = 3.0,
) -> list[MatchedPeakPair]:
    """Pair peaks if |y_b - y_r| <= dy_match."""
    pairs: list[MatchedPeakPair] = []
    used_r: set[int] = set()
    for pb in peaks_blue:
        best_j = -1
        best_dy = dy_match + 1.0
        for j, pr in enumerate(peaks_red):
            if j in used_r:
                continue
            dy = abs(pb.y_px - pr.y_px)
            if dy < best_dy:
                best_dy = dy
                best_j = j
        if best_j < 0:
            continue
        pr = peaks_red[best_j]
        used_r.add(best_j)
        y_mean = 0.5 * (pb.y_px + pr.y_px)
        sep_b = _pair_separation(peaks_blue, pb.y_px)
        sep_r = _pair_separation(peaks_red, pr.y_px)
        sep_consistency = abs(sep_b - sep_r) if sep_b >= 0 and sep_r >= 0 else -1.0
        pairs.append(
            MatchedPeakPair(
                y_blue=pb.y_px,
                y_red=pr.y_px,
                y_mean=y_mean,
                dy=best_dy,
                sep_consistency=sep_consistency,
                blue=pb,
                red=pr,
                score_narrow=1.0 / max(pb.fwhm_pix, pr.fwhm_pix, 0.5),
                score_prom=0.5 * (pb.prominence + pr.prominence),
            )
        )
    return pairs


def _pair_separation(peaks: list[PeakMeasurement], y_ref: float) -> float:
    if len(peaks) < 2:
        return -1.0
    ys = sorted(p.y_px for p in peaks)
    idx = int(np.argmin([abs(p.y_px - y_ref) for p in peaks]))
    y0 = peaks[idx].y_px
    others = [p.y_px for p in peaks if abs(p.y_px - y0) > 0.5]
    if not others:
        return -1.0
    nearest = min(others, key=lambda y: abs(y - y0))
    return abs(nearest - y0)


def peaks_from_profiles(
    prof_blue: np.ndarray,
    prof_red: np.ndarray,
    *,
    k: int = 6,
    y_lo: int | None = None,
    y_hi: int | None = None,
    prominence_mult: float = 2.0,
) -> tuple[list[PeakMeasurement], list[PeakMeasurement]]:
    from ai_extract.training.stage1_bounds import SEARCH_Y_HI, SEARCH_Y_LO

    _ = prominence_mult  # host-aware path uses dual prominence internally
    y0 = int(SEARCH_Y_LO if y_lo is None else y_lo)
    y1 = int(SEARCH_Y_HI if y_hi is None else y_hi)
    return (
        find_peaks_host_aware(prof_blue, arm_id=0, k=k, y_lo=y0, y_hi=y1),
        find_peaks_host_aware(prof_red, arm_id=1, k=k, y_lo=y0, y_hi=y1),
    )


def _pair_robust_score(p: MatchedPeakPair) -> float:
    """Prefer narrow paired peaks; do not weight raw prominence (host-dominated)."""
    mean_fwhm = 0.5 * (p.blue.fwhm_pix + p.red.fwhm_pix)
    narrow = 1.0 / max(mean_fwhm, 0.5)
    snr = min(p.blue.local_snr, p.red.local_snr)
    valley = 0.5 * (p.blue.valley_depth + p.red.valley_depth)
    return narrow * narrow * np.log1p(snr) * (1.0 + 0.02 * valley) / (1.0 + p.dy)


def _is_artifact_pair(p: MatchedPeakPair) -> bool:
    """Reject collapse artifacts: asymmetric one-arm-dominated narrow spikes only."""
    mean_fwhm = 0.5 * (p.blue.fwhm_pix + p.red.fwhm_pix)
    snr_lo = min(p.blue.local_snr, p.red.local_snr)
    snr_hi = max(p.blue.local_snr, p.red.local_snr)
    if mean_fwhm < 15.0 and snr_hi > 150.0 and snr_lo < 60.0:
        return True
    return False


def _is_spurious_narrow_pair(p: MatchedPeakPair, argmax_hint: float) -> bool:
    """Ultra-narrow paired peak far from argmax (noise spike) or on search-band edge."""
    mean_fwhm = _pair_mean_fwhm(p)
    if is_search_band_edge(p.y_mean):
        return True
    if mean_fwhm <= 4.5 and abs(p.y_mean - argmax_hint) > 8.0:
        return True
    return False


def _pair_mean_fwhm(p: MatchedPeakPair) -> float:
    return 0.5 * (p.blue.fwhm_pix + p.red.fwhm_pix)


def _pair_selection_score(p: MatchedPeakPair) -> float:
    """Prefer brighter, well-matched pairs; FWHM tie-break happens in pick_pair_center."""
    snr = min(p.blue.local_snr, p.red.local_snr)
    prom = 0.5 * (p.blue.prominence + p.red.prominence)
    return prom * min(snr, 50.0) / max(p.dy, 0.5)


def pick_pair_center(
    pairs: list[MatchedPeakPair],
    mode: str = "narrowest",
    *,
    y_lo: float = 65.0,
    y_hi: float = 95.0,
    argmax_hint: float | None = None,
) -> float | None:
    if not pairs:
        return None
    in_window = [p for p in pairs if y_lo <= p.y_mean <= y_hi]
    if not in_window:
        return None
    non_edge = [p for p in in_window if not is_search_band_edge(p.y_mean)]
    pairs_use = non_edge if non_edge else in_window
    if mode in ("narrowest", "production", "classical"):
        filtered = [p for p in pairs_use if not _is_artifact_pair(p)]
        if argmax_hint is not None:
            filtered = [p for p in filtered if not _is_spurious_narrow_pair(p, argmax_hint)]
        pool = filtered if filtered else pairs_use
        if argmax_hint is not None and not pool:
            pool = [p for p in pairs_use if not _is_artifact_pair(p)] or pairs_use
        if len(pool) == 1:
            return pool[0].y_mean
        if len(pool) >= 2:
            narrow = min(pool, key=_pair_mean_fwhm)
            wide = max(pool, key=_pair_mean_fwhm)
            if argmax_hint is not None and _is_spurious_narrow_pair(narrow, argmax_hint):
                return wide.y_mean
            if _pair_mean_fwhm(narrow) <= _pair_mean_fwhm(wide):
                return narrow.y_mean
        return max(pool, key=_pair_selection_score).y_mean
    if mode == "prominence":
        pairs_use = non_edge
        if not pairs_use:
            return None
        filtered = [p for p in pairs_use if not _is_artifact_pair(p)]
        if argmax_hint is not None:
            filtered = [p for p in filtered if not _is_spurious_narrow_pair(p, argmax_hint)]
        if not filtered:
            return None
        p = max(filtered, key=lambda x: x.score_prom)
    elif mode == "robust":
        p = max(pairs, key=_pair_robust_score)
    else:
        p = min(pairs, key=lambda x: x.dy)
    return p.y_mean


def pick_single_arm_peak(
    peaks: list[PeakMeasurement],
    mode: str = "narrowest",
) -> float | None:
    if not peaks:
        return None
    if mode == "narrowest":
        p = min(peaks, key=lambda x: x.fwhm_pix)
    elif mode == "prominence":
        p = max(peaks, key=lambda x: x.prominence)
    else:
        p = peaks[0]
    return p.y_px
