"""Encode / decode ``TraceFinderParams`` for network heads (per arm)."""
from __future__ import annotations

from dataclasses import fields

import math

import torch

from ai_extract.training.trace_finder_params import TraceFinderParams, _clamp_float, _clamp_int

# Order matches model head output (9 params per arm).
PARAM_NAMES: tuple[str, ...] = (
    "t_nsum",
    "t_step",
    "t_nlost",
    "t_order",
    "t_niterate",
    "t_low_reject",
    "t_high_reject",
    "t_width",
    "threshold",
)

_INT_FIELDS = frozenset({"t_nsum", "t_step", "t_nlost", "t_order", "t_niterate"})

_RANGES: dict[str, tuple[float, float]] = {
    "t_nsum": (40.0, 70.0),
    "t_step": (10.0, 30.0),
    "t_nlost": (5.0, 13.0),
    "t_order": (2.0, 4.0),
    "t_niterate": (1.0, 5.0),
    "t_low_reject": (2.0, 4.0),
    "t_high_reject": (2.0, 4.0),
    "t_width": (3.0, 8.0),
    "threshold": (0.0, 100.0),
}


def params_to_norm_vector(params: TraceFinderParams) -> torch.Tensor:
    """(9,) in [0, 1]."""
    vals = []
    for name in PARAM_NAMES:
        v = float(getattr(params, name))
        lo, hi = _RANGES[name]
        vals.append((v - lo) / max(hi - lo, 1e-6))
    return torch.tensor(vals, dtype=torch.float32).clamp(0.0, 1.0)


def norm_vector_to_params(vec: torch.Tensor) -> TraceFinderParams:
    """Decode (9,) or (B, 9) last dim → ``TraceFinderParams`` (first row if batched)."""
    if vec.ndim == 2:
        vec = vec[0]
    kw: dict = {}
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = _RANGES[name]
        v = lo + float(vec[i].item()) * (hi - lo)
        if not math.isfinite(v):
            v = 0.5 * (lo + hi)
        if name in _INT_FIELDS:
            v = _clamp_int(name, int(round(v)))
        else:
            v = _clamp_float(name, float(v))
        kw[name] = v
    valid = {f.name for f in fields(TraceFinderParams)}
    return TraceFinderParams(**{k: kw[k] for k in kw if k in valid})


def norm_batch_to_params_list(vec: torch.Tensor) -> list[TraceFinderParams]:
    """(B, 9) → list of B param structs."""
    out: list[TraceFinderParams] = []
    for i in range(vec.shape[0]):
        out.append(norm_vector_to_params(vec[i]))
    return out


def straight_through_round_norm(vec: torch.Tensor) -> torch.Tensor:
    """STE: forward rounded int slots, backward through continuous vec."""
    out = vec.clone()
    for i, name in enumerate(PARAM_NAMES):
        if name not in _INT_FIELDS:
            continue
        lo, hi = _RANGES[name]
        cont = lo + vec[..., i] * (hi - lo)
        rounded = torch.round(cont)
        ste = rounded - cont.detach() + cont
        out[..., i] = ((ste - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
    return out
