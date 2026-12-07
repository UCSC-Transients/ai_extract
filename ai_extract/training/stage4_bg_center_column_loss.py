"""Stage 4 synthetic diagnostic: empirical background fit versus saved component truth."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from ai_extract.training.galaxy_aperture_shape_loss import (
    DEFAULT_NOISE_FLOOR_COUNTS,
    continuum_mask,
)
from ai_extract.training.synthetic_bg_truth import ForwardBgTruth1d, analytic_bg_truth_at_offset
from ai_extract.utils.simple_apall import fit_background_line_coeffs

DEFAULT_HALF_WIDTH_PX = 2.5  # integrate y′ ∈ [−2.5, +2.5] with trace at y′ = 0


@dataclass(frozen=True)
class CenterColumnScore:
    x: int
    trace_y: float
    y0: int
    y1: int
    raw_mse: float  # ∫ |g/b − 1| dy′ (kept name for log/plot compat)
    norm_score: float
    sigma: float
    in_mask: bool


@dataclass(frozen=True)
class CenterColumnLossDetail:
    arm_loss: float
    pair_loss: float
    columns: tuple[CenterColumnScore, ...]


def _safe_denominator(b_val: float, *, ratio_floor: float) -> float:
    floor = max(float(ratio_floor), 1e-6)
    if abs(b_val) >= floor:
        return float(b_val)
    return floor if b_val >= 0.0 else -floor


def eval_background_line(intercept: float, slope: float, y_offset: float | np.ndarray) -> float | np.ndarray:
    """Apall-style linear background ``b(y′) = intercept + slope * y′``."""
    return float(intercept) + float(slope) * np.asarray(y_offset, dtype=np.float64)


def trace_window_ratio_integral(
    intercept: float,
    slope: float,
    *,
    forward: ForwardBgTruth1d,
    x_col: int,
    sn_trace_y: float,
    ny: int,
    nx: int,
    half_width_px: float = DEFAULT_HALF_WIDTH_PX,
    ratio_floor: float = DEFAULT_NOISE_FLOOR_COUNTS,
) -> float:
    """∫ | g/b − 1 | dy′ with synthetic reference ``g`` and fitted line ``b``."""
    w = float(half_width_px)
    if w <= 0.0:
        return float("nan")
    x_col = int(x_col)

    def integrand(y_offset: float) -> float:
        b_val = float(eval_background_line(intercept, slope, y_offset))
        g_val = float(
            analytic_bg_truth_at_offset(
                y_offset,
                forward=forward,
                x_col=x_col,
                sn_trace_y=sn_trace_y,
                ny=ny,
                nx=nx,
            )
        )
        return abs(g_val / _safe_denominator(b_val, ratio_floor=ratio_floor) - 1.0)

    integral, _ = quad(integrand, -w, w, limit=200)
    return float(integral)


def trace_window_row_bounds(trace_y: float, ny: int, *, half_width_px: float) -> tuple[int, int]:
    y_lo = float(trace_y) - float(half_width_px)
    y_hi = float(trace_y) + float(half_width_px)
    return max(0, int(np.floor(y_lo))), min(int(ny) - 1, int(np.ceil(y_hi)))


def _per_column_scores(
    trace_y: np.ndarray,
    science_2d: np.ndarray,
    apall_params: dict,
    forward: ForwardBgTruth1d,
    *,
    half_width_px: float = DEFAULT_HALF_WIDTH_PX,
    ratio_floor: float = DEFAULT_NOISE_FLOOR_COUNTS,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_ap: np.ndarray | None = None,
    gal_truth_ap: np.ndarray | None = None,
) -> tuple[list[float], list[CenterColumnScore]]:
    sci = np.asarray(science_2d, dtype=np.float64)
    trace = np.asarray(trace_y, dtype=np.float64).ravel()
    ny, nx = sci.shape
    if trace.size != nx or forward.gal_trace.size != nx:
        return [], []

    gal = None if gal_truth_ap is None else np.asarray(gal_truth_ap, dtype=np.float64).ravel()[:nx]
    sky = None if sky_ap is None else np.asarray(sky_ap, dtype=np.float64).ravel()[:nx]
    mask = continuum_mask(
        n=nx,
        sky_ap=sky,
        gal_truth=gal,
        sky_line_peaks=sky_line_peaks,
    )

    scores: list[float] = []
    details: list[CenterColumnScore] = []
    for x in range(nx):
        line = fit_background_line_coeffs(sci[:, x], float(trace[x]), apall_params)
        if line is None:
            integral = float("nan")
        else:
            intercept, slope = line
            integral = trace_window_ratio_integral(
                intercept,
                slope,
                forward=forward,
                x_col=x,
                sn_trace_y=float(trace[x]),
                ny=ny,
                nx=nx,
                half_width_px=half_width_px,
                ratio_floor=ratio_floor,
            )
        y0, y1 = trace_window_row_bounds(float(trace[x]), ny, half_width_px=half_width_px)
        in_m = bool(mask[x]) and np.isfinite(integral)
        details.append(
            CenterColumnScore(
                x=int(x),
                trace_y=float(trace[x]),
                y0=int(y0),
                y1=int(y1),
                raw_mse=float(integral),
                norm_score=float(integral),
                sigma=float("nan"),
                in_mask=in_m,
            )
        )
        if in_m:
            scores.append(float(integral))

    return scores, details


def _aggregate_arm_loss(scores: list[float]) -> float:
    if not scores:
        return float("nan")
    return float(np.mean(np.asarray(scores, dtype=np.float64)))


def bg_center_column_loss(
    fit_2d: np.ndarray,
    truth_2d: np.ndarray,
    trace_y: np.ndarray,
    image_2d: np.ndarray,
    apall_params: dict,
    forward: ForwardBgTruth1d,
    *,
    half_width_px: float = DEFAULT_HALF_WIDTH_PX,
    ratio_floor: float = DEFAULT_NOISE_FLOOR_COUNTS,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_ap: np.ndarray | None = None,
    gal_truth_ap: np.ndarray | None = None,
) -> float:
    _ = fit_2d, truth_2d
    scores, _ = _per_column_scores(
        trace_y,
        image_2d,
        apall_params,
        forward,
        half_width_px=half_width_px,
        ratio_floor=ratio_floor,
        sky_line_peaks=sky_line_peaks,
        sky_ap=sky_ap,
        gal_truth_ap=gal_truth_ap,
    )
    return _aggregate_arm_loss(scores)


def bg_center_column_loss_detail(
    fit_2d: np.ndarray,
    truth_2d: np.ndarray,
    trace_y: np.ndarray,
    image_2d: np.ndarray,
    apall_params: dict,
    forward: ForwardBgTruth1d,
    *,
    half_width_px: float = DEFAULT_HALF_WIDTH_PX,
    ratio_floor: float = DEFAULT_NOISE_FLOOR_COUNTS,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_ap: np.ndarray | None = None,
    gal_truth_ap: np.ndarray | None = None,
) -> CenterColumnLossDetail:
    _ = fit_2d, truth_2d
    scores, columns = _per_column_scores(
        trace_y,
        image_2d,
        apall_params,
        forward,
        half_width_px=half_width_px,
        ratio_floor=ratio_floor,
        sky_line_peaks=sky_line_peaks,
        sky_ap=sky_ap,
        gal_truth_ap=gal_truth_ap,
    )
    arm = _aggregate_arm_loss(scores)
    return CenterColumnLossDetail(arm_loss=arm, pair_loss=arm, columns=tuple(columns))


def pick_spread_column_indices(nx: int, n_pick: int = 5) -> list[int]:
    if nx <= 0:
        return []
    if n_pick <= 1:
        return [nx // 2]
    fracs = np.linspace(0.15, 0.85, num=int(n_pick))
    return sorted({int(round(f * (nx - 1))) for f in fracs})


def pick_worst_column_indices(detail: CenterColumnLossDetail, n_pick: int = 5) -> list[int]:
    ranked = sorted(
        [c for c in detail.columns if c.in_mask and np.isfinite(c.norm_score)],
        key=lambda c: c.norm_score,
        reverse=True,
    )
    return [c.x for c in ranked[: max(1, int(n_pick))]]
