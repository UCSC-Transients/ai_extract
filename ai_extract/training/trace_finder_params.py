"""``simple_apall.find_trace`` / IRAF aptrace trace-finder parameters."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Iterator

# IRAF apall defaults (apextract package).
DEFAULT_T_WIDTH_PX = 5.0
DEFAULT_CENTER_RADIUS_PX = 10.0
DEFAULT_CENTER_THRESHOLD = 0.0

# Legacy alias used before ``t_width`` was explicit.
DEFAULT_APERTURE_WIDTH_PX = DEFAULT_T_WIDTH_PX
DEFAULT_PEAK_SEARCH_HALF_WIDTH_PX = DEFAULT_APERTURE_WIDTH_PX / 2.0


@dataclass(frozen=True)
class TraceFinderParams:
    """
    Trace-finding parameters for ``find_trace`` (IRAF aptrace semantics).

    ``t_width`` — centering width for ``center1d`` (IRAF ``t_width`` / apall ``width``).
    ``radius`` — peak search radius around the seeded y (IRAF ``radius``).
    ``threshold`` — min peak-range in search window (IRAF ``threshold``).
    """

    t_nsum: int = 50
    t_step: int = 20
    t_nlost: int = 9
    t_order: int = 3
    t_niterate: int = 3
    t_low_reject: float = 3.0
    t_high_reject: float = 3.0
    t_width: float = DEFAULT_T_WIDTH_PX
    radius: float = DEFAULT_CENTER_RADIUS_PX
    threshold: float = DEFAULT_CENTER_THRESHOLD

    def t_regions(self, nx: int) -> list[tuple[int, int]]:
        return [(0, int(nx))]

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> TraceFinderParams:
        d = dict(d)
        if "threshold" not in d and "sn_threshold" in d:
            d["threshold"] = d["sn_threshold"]
        if "t_width" not in d and "width" in d:
            d["t_width"] = d["width"]
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_json_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> TraceFinderParams:
        with open(path) as f:
            return cls.from_json_dict(json.load(f))


_INTEGER_STEPS: dict[str, tuple[int, ...]] = {
    "t_nsum": (40, 50, 60, 70),
    "t_step": (10, 15, 20, 25, 30),
    "t_nlost": (5, 7, 9, 11, 13),
    "t_order": (2, 3, 4),
    "t_niterate": (1, 2, 3, 4, 5),
}

_FLOAT_STEPS: dict[str, tuple[float, ...]] = {
    "t_low_reject": (2.0, 2.5, 3.0, 3.5, 4.0),
    "t_high_reject": (2.0, 2.5, 3.0, 3.5, 4.0),
    "t_width": (3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
    "threshold": (0.0, 10.0, 25.0, 50.0, 100.0),
}


def _clamp_int(name: str, value: int) -> int:
    if name == "t_nsum":
        return int(max(10, min(120, value)))
    if name == "t_step":
        return int(max(4, min(60, value)))
    if name == "t_nlost":
        return int(max(1, min(30, value)))
    if name == "t_order":
        return int(max(1, min(5, value)))
    if name == "t_niterate":
        return int(max(0, min(10, value)))
    return value


def _clamp_float(name: str, value: float) -> float:
    if name == "t_width":
        return float(max(2.0, min(12.0, value)))
    if name == "threshold":
        return float(max(0.0, min(500.0, value)))
    return float(value)


def iter_coordinate_neighbors(params: TraceFinderParams) -> Iterator[TraceFinderParams]:
    """One-at-a-time perturbations (for greedy / iterative tuning)."""
    cur = params
    for name, choices in _INTEGER_STEPS.items():
        for v in choices:
            if v == getattr(cur, name):
                continue
            yield replace(cur, **{name: _clamp_int(name, v)})
    for name, choices in _FLOAT_STEPS.items():
        for v in choices:
            if v == getattr(cur, name):
                continue
            kw = {name: _clamp_float(name, float(v))}
            yield replace(cur, **kw)


def iter_random_candidates(
    params: TraceFinderParams,
    *,
    n: int,
    rng,
) -> Iterator[TraceFinderParams]:
    """Random nearby candidates (bootstrap before coordinate passes)."""
    for _ in range(n):
        p = params
        for name, choices in _INTEGER_STEPS.items():
            if rng.random() < 0.35:
                p = replace(p, **{name: _clamp_int(name, int(rng.choice(choices)))})
        for name, choices in _FLOAT_STEPS.items():
            if rng.random() < 0.25:
                p = replace(p, **{name: _clamp_float(name, float(rng.choice(choices)))})
        yield p
