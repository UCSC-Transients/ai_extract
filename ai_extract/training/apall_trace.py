"""Trace spines via ``simple_apall.find_trace`` (pixel-Legendre on 2D science images)."""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any

import numpy as np

from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.training.trace_stability import (
    TraceStabilityResult,
    TraceStabilitySpec,
    assess_trace_find_result,
    assess_trace_pair_from_find,
    log_trace_stability,
)
from ai_extract.utils.simple_apall import find_trace

DEFAULT_TRACE_STABILITY = TraceStabilitySpec()


@dataclass
class TraceFindResult:
    """Spine plus sample points from ``find_trace`` (for diagnostics)."""

    y_spine: np.ndarray
    x_samples: np.ndarray
    y_samples: np.ndarray
    fit_mask: np.ndarray
    leg_coeff: np.ndarray | None
    sample_fit_residuals: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.x_samples.size)


def _stab_kw(
    *,
    max_sample_jump_px: float = DEFAULT_TRACE_STABILITY.max_sample_jump_px,
    max_drift_from_center_px: float = DEFAULT_TRACE_STABILITY.max_drift_from_center_px,
) -> dict[str, float]:
    return {
        "max_sample_jump_px": float(max_sample_jump_px),
        "max_drift_from_center_px": float(max_drift_from_center_px),
    }


def _find_trace_raw(
    image: np.ndarray,
    center_guess: float,
    *,
    trace_params: TraceFinderParams | None = None,
    max_sample_jump_px: float = DEFAULT_TRACE_STABILITY.max_sample_jump_px,
    max_drift_from_center_px: float = DEFAULT_TRACE_STABILITY.max_drift_from_center_px,
    start_x: int | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"expected 2D (ny, nx), got {img.shape}")
    _ny, nx = img.shape
    tp = trace_params or TraceFinderParams()
    if start_x is None:
        start_x = int(nx // 2)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if not verbose else contextlib.nullcontext():
        leg_coeff, x_vals, y_vals, fit_mask = find_trace(
            img,
            float(center_guess),
            start_x=int(start_x),
            t_nsum=int(tp.t_nsum),
            t_step=int(tp.t_step),
            t_nlost=int(tp.t_nlost),
            t_order=int(tp.t_order),
            t_regions=tp.t_regions(nx),
            t_niterate=int(tp.t_niterate),
            t_low_reject=float(tp.t_low_reject),
            t_high_reject=float(tp.t_high_reject),
            t_width=float(tp.t_width),
            radius=float(tp.radius),
            threshold=float(tp.threshold),
            params=None,
            plot=False,
            axs=None,
            verbose=verbose,
            **_stab_kw(
                max_sample_jump_px=max_sample_jump_px,
                max_drift_from_center_px=max_drift_from_center_px,
            ),
        )
    x_samples = np.asarray(x_vals if x_vals is not None else [], dtype=np.float64)
    y_samples = np.asarray(y_vals if y_vals is not None else [], dtype=np.float64)
    fit_mask = np.asarray(
        fit_mask if fit_mask is not None else np.ones_like(y_samples, dtype=bool),
        dtype=bool,
    )
    if fit_mask.size != y_samples.size:
        fit_mask = np.ones_like(y_samples, dtype=bool)
    return leg_coeff, x_samples, y_samples, fit_mask


def find_trace_spine_detail(
    image: np.ndarray,
    center_guess: float,
    *,
    trace_params: TraceFinderParams | None = None,
    max_sample_jump_px: float = DEFAULT_TRACE_STABILITY.max_sample_jump_px,
    max_drift_from_center_px: float = DEFAULT_TRACE_STABILITY.max_drift_from_center_px,
    start_x: int | None = None,
    verbose: bool = False,
) -> TraceFindResult:
    """Run ``find_trace`` and return spine + sample metadata for plotting."""
    img = np.asarray(image, dtype=np.float64)
    _ny, nx = img.shape
    leg_coeff, x_samples, y_samples, fit_mask = _find_trace_raw(
        img,
        center_guess,
        trace_params=trace_params,
        max_sample_jump_px=max_sample_jump_px,
        max_drift_from_center_px=max_drift_from_center_px,
        start_x=start_x,
        verbose=verbose,
    )
    if leg_coeff is not None:
        y_spine = np.polynomial.legendre.legval(np.arange(nx, dtype=np.float64), leg_coeff).astype(
            np.float64
        )
        if x_samples.size:
            y_fit_at_samples = np.polynomial.legendre.legval(x_samples, leg_coeff).astype(np.float64)
            sample_res = y_samples - y_fit_at_samples
        else:
            sample_res = np.array([], dtype=np.float64)
    else:
        y_spine = np.full(nx, float(center_guess), dtype=np.float64)
        sample_res = np.array([], dtype=np.float64)
    return TraceFindResult(
        y_spine=y_spine,
        x_samples=x_samples,
        y_samples=y_samples,
        fit_mask=fit_mask,
        leg_coeff=leg_coeff,
        sample_fit_residuals=sample_res,
    )


def find_trace_spine_y(
    image: np.ndarray,
    center_guess: float,
    *,
    trace_params: TraceFinderParams | None = None,
    max_sample_jump_px: float = DEFAULT_TRACE_STABILITY.max_sample_jump_px,
    max_drift_from_center_px: float = DEFAULT_TRACE_STABILITY.max_drift_from_center_px,
    start_x: int | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Run ``find_trace`` and return y(x) for every column (length nx)."""
    return find_trace_spine_detail(
        image,
        center_guess,
        trace_params=trace_params,
        max_sample_jump_px=max_sample_jump_px,
        max_drift_from_center_px=max_drift_from_center_px,
        start_x=start_x,
        verbose=verbose,
    ).y_spine


def _resolve_pair_centers(
    center_guess: float,
    *,
    center_guess_blue: float | None = None,
    center_guess_red: float | None = None,
) -> tuple[float, float]:
    cb = float(center_guess if center_guess_blue is None else center_guess_blue)
    cr = float(center_guess if center_guess_red is None else center_guess_red)
    return cb, cr


def find_trace_spine_pair(
    blue_image: np.ndarray,
    red_image: np.ndarray,
    center_guess: float,
    *,
    center_guess_blue: float | None = None,
    center_guess_red: float | None = None,
    trace_params: TraceFinderParams | None = None,
    trace_params_blue: TraceFinderParams | None = None,
    trace_params_red: TraceFinderParams | None = None,
    max_sample_jump_px: float = DEFAULT_TRACE_STABILITY.max_sample_jump_px,
    max_drift_from_center_px: float = DEFAULT_TRACE_STABILITY.max_drift_from_center_px,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Blue and red arm spines; separate center and ``t_*`` per arm when provided."""
    cb, cr = _resolve_pair_centers(
        center_guess, center_guess_blue=center_guess_blue, center_guess_red=center_guess_red
    )
    shared = trace_params
    tp_b = trace_params_blue if trace_params_blue is not None else shared
    tp_r = trace_params_red if trace_params_red is not None else shared
    kw: dict[str, Any] = {
        **_stab_kw(
            max_sample_jump_px=max_sample_jump_px,
            max_drift_from_center_px=max_drift_from_center_px,
        ),
        "verbose": verbose,
    }
    return (
        find_trace_spine_y(blue_image, cb, trace_params=tp_b, **kw),
        find_trace_spine_y(red_image, cr, trace_params=tp_r, **kw),
    )


def find_trace_spine_pair_detail(
    blue_image: np.ndarray,
    red_image: np.ndarray,
    center_guess: float,
    *,
    center_guess_blue: float | None = None,
    center_guess_red: float | None = None,
    trace_params: TraceFinderParams | None = None,
    trace_params_blue: TraceFinderParams | None = None,
    trace_params_red: TraceFinderParams | None = None,
    max_sample_jump_px: float = DEFAULT_TRACE_STABILITY.max_sample_jump_px,
    max_drift_from_center_px: float = DEFAULT_TRACE_STABILITY.max_drift_from_center_px,
    verbose: bool = False,
) -> tuple[TraceFindResult, TraceFindResult]:
    cb, cr = _resolve_pair_centers(
        center_guess, center_guess_blue=center_guess_blue, center_guess_red=center_guess_red
    )
    shared = trace_params
    tp_b = trace_params_blue if trace_params_blue is not None else shared
    tp_r = trace_params_red if trace_params_red is not None else shared
    kw: dict[str, Any] = {
        **_stab_kw(
            max_sample_jump_px=max_sample_jump_px,
            max_drift_from_center_px=max_drift_from_center_px,
        ),
        "verbose": verbose,
    }
    return (
        find_trace_spine_detail(blue_image, cb, trace_params=tp_b, **kw),
        find_trace_spine_detail(red_image, cr, trace_params=tp_r, **kw),
    )


def find_trace_spine_pair_stable(
    blue_image: np.ndarray,
    red_image: np.ndarray,
    center_guess: float,
    *,
    center_guess_blue: float | None = None,
    center_guess_red: float | None = None,
    trace_params: TraceFinderParams | None = None,
    trace_params_blue: TraceFinderParams | None = None,
    trace_params_red: TraceFinderParams | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, TraceStabilityResult]:
    """Spines plus stability assessment (invalid if off-chip or span > 20 px)."""
    cb, cr = _resolve_pair_centers(
        center_guess, center_guess_blue=center_guess_blue, center_guess_red=center_guess_red
    )
    blue, red = find_trace_spine_pair_detail(
        blue_image,
        red_image,
        center_guess,
        center_guess_blue=cb,
        center_guess_red=cr,
        trace_params=trace_params,
        trace_params_blue=trace_params_blue,
        trace_params_red=trace_params_red,
        verbose=verbose,
    )
    tp = trace_params_blue or trace_params_red or trace_params or TraceFinderParams()
    stab = assess_trace_pair_from_find(
        blue.leg_coeff,
        blue.y_spine,
        blue.n_samples,
        red.leg_coeff,
        red.y_spine,
        red.n_samples,
        t_order=int(tp.t_order),
        center_guess=float(0.5 * (cb + cr)),
    )
    return blue.y_spine, red.y_spine, stab


def find_trace_spine_pair_stable_with_detail(
    blue_image: np.ndarray,
    red_image: np.ndarray,
    center_guess: float,
    *,
    trace_params: TraceFinderParams | None = None,
    trace_params_blue: TraceFinderParams | None = None,
    trace_params_red: TraceFinderParams | None = None,
    verbose: bool = False,
    log_unstable: bool = False,
    obs_tag: str = "",
) -> tuple[np.ndarray, np.ndarray, TraceFindResult, TraceFindResult, TraceStabilityResult]:
    """Spines + find metadata + stability (includes insufficient-sample failures)."""
    blue, red = find_trace_spine_pair_detail(
        blue_image,
        red_image,
        center_guess,
        trace_params=trace_params,
        trace_params_blue=trace_params_blue,
        trace_params_red=trace_params_red,
        verbose=verbose,
    )
    tp_b = trace_params_blue if trace_params_blue is not None else trace_params
    tp_r = trace_params_red if trace_params_red is not None else trace_params
    t_order = int((tp_b or tp_r or TraceFinderParams()).t_order)
    stab = assess_trace_pair_from_find(
        blue.leg_coeff,
        blue.y_spine,
        blue.n_samples,
        red.leg_coeff,
        red.y_spine,
        red.n_samples,
        t_order=t_order,
        center_guess=float(center_guess),
    )
    if log_unstable and not stab.valid:
        for arm, detail in (("blue", blue), ("red", red)):
            arm_st = assess_trace_find_result(
                leg_coeff=detail.leg_coeff,
                y_spine=detail.y_spine,
                n_column_samples=detail.n_samples,
                t_order=t_order,
                center_guess=float(center_guess),
            )
            if not arm_st.valid:
                log_trace_stability(arm_st, obs_tag=obs_tag, arm=arm)
    return blue.y_spine, red.y_spine, blue, red, stab


def find_trace_spine_pair_stable_detail(
    blue_image: np.ndarray,
    red_image: np.ndarray,
    center_guess: float,
    *,
    center_guess_blue: float | None = None,
    center_guess_red: float | None = None,
    trace_params: TraceFinderParams | None = None,
    trace_params_blue: TraceFinderParams | None = None,
    trace_params_red: TraceFinderParams | None = None,
    verbose: bool = False,
) -> tuple[TraceFindResult, TraceFindResult, TraceStabilityResult]:
    cb, cr = _resolve_pair_centers(
        center_guess, center_guess_blue=center_guess_blue, center_guess_red=center_guess_red
    )
    blue, red = find_trace_spine_pair_detail(
        blue_image,
        red_image,
        center_guess,
        center_guess_blue=cb,
        center_guess_red=cr,
        trace_params=trace_params,
        trace_params_blue=trace_params_blue,
        trace_params_red=trace_params_red,
        verbose=verbose,
    )
    tp = trace_params_blue or trace_params_red or trace_params or TraceFinderParams()
    stab = assess_trace_pair_from_find(
        blue.leg_coeff,
        blue.y_spine,
        blue.n_samples,
        red.leg_coeff,
        red.y_spine,
        red.n_samples,
        t_order=int(tp.t_order),
        center_guess=float(0.5 * (cb + cr)),
    )
    return blue, red, stab


def combined_arm_residuals_apall(
    y_pred_b: np.ndarray,
    y_true_b: np.ndarray,
    y_pred_r: np.ndarray,
    y_true_r: np.ndarray,
) -> np.ndarray:
    """Per-column mean |Δy| across arms."""
    return 0.5 * (np.abs(y_pred_b - y_true_b) + np.abs(y_pred_r - y_true_r))
