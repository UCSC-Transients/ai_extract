"""Reject or penalize unphysical trace spines (off-chip, huge span, spikes, failed fits)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ai_extract.training.stage1_bounds import CHIP_Y_FULL_HI, CHIP_Y_FULL_LO

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TraceStabilitySpec:
    y_min: float = float(CHIP_Y_FULL_LO)
    y_max: float = float(CHIP_Y_FULL_HI)
    max_y_span_px: float = 20.0
    max_adjacent_step_px: float = 8.0
    """Max |Δy| between consecutive trace sample groups before aborting that walk."""
    max_sample_jump_px: float = 5.0
    """Max |y_peak − center_guess| for an accepted sample (reject galaxy lock-on)."""
    max_drift_from_center_px: float = 10.0
    invalid_loss: float = 1e6
    min_fit_samples: int = 4
    """Need at least ``t_order+1`` column samples for a Legendre fit (default order 3)."""


@dataclass
class TraceStabilityResult:
    valid: bool
    penalty: float
    y_span: float
    max_step: float
    off_chip: bool
    reason: str = ""
    n_samples: int = 0
    has_legendre_fit: bool = True

    def user_message(self, *, obs_tag: str = "", arm: str = "") -> str:
        prefix = f"{obs_tag} {arm}".strip()
        if self.valid:
            return f"{prefix}: trace ok ({self.n_samples} samples)".strip()
        msg = {
            "insufficient_samples": "could not find enough column peaks to fit a trace",
            "constant_spine_fallback": "too few peaks; using flat spine at center (no Legendre fit)",
            "empty": "no trace samples",
            "off_chip": "trace left the chip",
        }.get(self.reason, self.reason)
        return f"{prefix}: UNSTABLE — {msg}".strip()


def log_trace_stability(result: TraceStabilityResult, *, obs_tag: str = "", arm: str = "") -> None:
    """Log at WARNING when the tracer did not produce a trustworthy spine."""
    text = result.user_message(obs_tag=obs_tag, arm=arm)
    if result.valid:
        logger.debug(text)
    else:
        logger.warning(text)


def assess_trace_spine(
    y: np.ndarray,
    spec: TraceStabilitySpec | None = None,
) -> TraceStabilityResult:
    """Return whether spine is allowed and a soft penalty (0 if fully valid)."""
    spec = spec or TraceStabilitySpec()
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size == 0:
        return TraceStabilityResult(
            valid=False,
            penalty=spec.invalid_loss,
            y_span=0.0,
            max_step=0.0,
            off_chip=True,
            reason="empty",
            n_samples=0,
            has_legendre_fit=False,
        )

    off_lo = bool(np.any(y < spec.y_min))
    off_hi = bool(np.any(y > spec.y_max))
    off_chip = off_lo or off_hi
    y_span = float(np.max(y) - np.min(y))
    if y.size > 1:
        max_step = float(np.max(np.abs(np.diff(y))))
    else:
        max_step = 0.0

    if off_chip:
        return TraceStabilityResult(
            valid=False,
            penalty=spec.invalid_loss,
            y_span=y_span,
            max_step=max_step,
            off_chip=True,
            reason="off_chip",
            n_samples=int(y.size),
        )
    if y_span > spec.max_y_span_px:
        return TraceStabilityResult(
            valid=False,
            penalty=spec.invalid_loss,
            y_span=y_span,
            max_step=max_step,
            off_chip=False,
            reason=f"span>{spec.max_y_span_px}",
            n_samples=int(y.size),
        )
    if max_step > spec.max_adjacent_step_px:
        return TraceStabilityResult(
            valid=False,
            penalty=spec.invalid_loss,
            y_span=y_span,
            max_step=max_step,
            off_chip=False,
            reason=f"step>{spec.max_adjacent_step_px}",
            n_samples=int(y.size),
        )

    margin = 2.0
    soft = 0.0
    soft += float(np.mean(np.maximum(0.0, (spec.y_min + margin) - y) ** 2))
    soft += float(np.mean(np.maximum(0.0, y - (spec.y_max - margin)) ** 2))
    span_excess = max(0.0, y_span - 0.75 * spec.max_y_span_px)
    soft += span_excess * span_excess
    return TraceStabilityResult(
        valid=True,
        penalty=soft,
        y_span=y_span,
        max_step=max_step,
        off_chip=False,
        reason="ok",
        n_samples=int(y.size),
    )


def assess_trace_find_result(
    *,
    leg_coeff: np.ndarray | None,
    y_spine: np.ndarray,
    n_column_samples: int,
    t_order: int = 3,
    center_guess: float | None = None,
    spec: TraceStabilitySpec | None = None,
) -> TraceStabilityResult:
    """
  Assess a ``find_trace`` outcome: failed Legendre fit, constant fallback, then spine shape.
    """
    spec = spec or TraceStabilitySpec()
    min_n = max(int(spec.min_fit_samples), int(t_order) + 1)
    n_col = int(n_column_samples)

    if leg_coeff is None or n_col < min_n:
        reason = "insufficient_samples" if n_col < min_n else "insufficient_samples"
        return TraceStabilityResult(
            valid=False,
            penalty=spec.invalid_loss,
            y_span=float(np.max(y_spine) - np.min(y_spine)) if y_spine.size else 0.0,
            max_step=0.0,
            off_chip=False,
            reason=reason,
            n_samples=n_col,
            has_legendre_fit=False,
        )

    y = np.asarray(y_spine, dtype=np.float64).ravel()
    if center_guess is not None and y.size > 1:
        span = float(np.max(y) - np.min(y))
        if span < 1e-6 and np.allclose(y, float(center_guess), atol=1e-4):
            return TraceStabilityResult(
                valid=False,
                penalty=spec.invalid_loss,
                y_span=span,
                max_step=0.0,
                off_chip=False,
                reason="constant_spine_fallback",
                n_samples=n_col,
                has_legendre_fit=False,
            )

    out = assess_trace_spine(y, spec)
    out.n_samples = n_col
    out.has_legendre_fit = True
    return out


def assess_trace_pair(
    y_blue: np.ndarray,
    y_red: np.ndarray,
    spec: TraceStabilitySpec | None = None,
) -> TraceStabilityResult:
    b = assess_trace_spine(y_blue, spec)
    r = assess_trace_spine(y_red, spec)
    valid = b.valid and r.valid
    penalty = b.penalty + r.penalty
    reason = b.reason if not b.valid else (r.reason if not r.valid else "ok")
    return TraceStabilityResult(
        valid=valid,
        penalty=penalty,
        y_span=max(b.y_span, r.y_span),
        max_step=max(b.max_step, r.max_step),
        off_chip=b.off_chip or r.off_chip,
        reason=reason,
        n_samples=b.n_samples + r.n_samples,
        has_legendre_fit=b.has_legendre_fit and r.has_legendre_fit,
    )


def assess_trace_pair_from_find(
    blue_leg: np.ndarray | None,
    blue_spine: np.ndarray,
    blue_n: int,
    red_leg: np.ndarray | None,
    red_spine: np.ndarray,
    red_n: int,
    *,
    t_order: int = 3,
    center_guess: float | None = None,
    spec: TraceStabilitySpec | None = None,
) -> TraceStabilityResult:
    """Stability for blue+red including insufficient-sample / flat-spine failures."""
    spec = spec or TraceStabilitySpec()
    b = assess_trace_find_result(
        leg_coeff=blue_leg,
        y_spine=blue_spine,
        n_column_samples=blue_n,
        t_order=t_order,
        center_guess=center_guess,
        spec=spec,
    )
    r = assess_trace_find_result(
        leg_coeff=red_leg,
        y_spine=red_spine,
        n_column_samples=red_n,
        t_order=t_order,
        center_guess=center_guess,
        spec=spec,
    )
    valid = b.valid and r.valid
    reason = b.reason if not b.valid else (r.reason if not r.valid else "ok")
    return TraceStabilityResult(
        valid=valid,
        penalty=b.penalty + r.penalty,
        y_span=max(b.y_span, r.y_span),
        max_step=max(b.max_step, r.max_step),
        off_chip=b.off_chip or r.off_chip,
        reason=reason,
        n_samples=b.n_samples + r.n_samples,
        has_legendre_fit=b.has_legendre_fit and r.has_legendre_fit,
    )
