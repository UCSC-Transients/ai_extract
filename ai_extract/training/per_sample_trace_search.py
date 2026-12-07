"""Per-observation, per-arm search for best ``t_*`` vs simulator truth spine."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai_extract.training.apall_trace import combined_arm_residuals_apall, find_trace_spine_y
from ai_extract.training.trace_stability import TraceStabilitySpec, assess_trace_spine
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.simulator_truth_trace import simulator_spine_y
from ai_extract.training.trace_finder_params import (
    TraceFinderParams,
    iter_coordinate_neighbors,
    iter_random_candidates,
)
from ai_extract.training.trace_param_decode import params_to_norm_vector


@dataclass
class ArmSearchResult:
    params: TraceFinderParams
    residual: float
    norm: list[float]


def search_best_params_one_arm(
    image: np.ndarray,
    center_y: float,
    y_true: np.ndarray,
    *,
    start: TraceFinderParams | None = None,
    random_trials: int = 12,
    coordinate_passes: int = 3,
    unstable_weight: float = 1.0,
    stab_spec: TraceStabilitySpec | None = None,
    rng: np.random.Generator | None = None,
) -> ArmSearchResult:
    """Greedy random + coordinate search for one 2D arm."""
    rng = rng or np.random.default_rng(0)
    stab_spec = stab_spec or TraceStabilitySpec()
    current = start or TraceFinderParams()

    def _score(params: TraceFinderParams) -> float:
        y_p = find_trace_spine_y(
            image,
            center_y,
            trace_params=params,
        )
        st = assess_trace_spine(y_p, stab_spec)
        if not st.valid:
            return float(stab_spec.invalid_loss)
        return float(np.abs(y_p - y_true).mean()) + unstable_weight * st.penalty

    best_res = _score(current)
    best = current

    for cand in iter_random_candidates(current, n=random_trials, rng=rng):
        res = _score(cand)
        if res < best_res:
            best_res, best, current = res, cand, cand

    for _ in range(coordinate_passes):
        improved = False
        for cand in iter_coordinate_neighbors(current):
            res = _score(cand)
            if res < best_res:
                best_res, best, current, improved = res, cand, cand, True
        if not improved:
            break

    return ArmSearchResult(
        params=best,
        residual=best_res,
        norm=params_to_norm_vector(best).tolist(),
    )


def search_spectrum_pair(
    blue_image: np.ndarray,
    red_image: np.ndarray,
    center_y: float,
    trace_blue_bcd: np.ndarray,
    trace_red_bcd: np.ndarray,
    *,
    seed: int = 0,
    **search_kw: Any,
) -> dict[str, Any]:
    nx = blue_image.shape[1]
    y_true_b = simulator_spine_y(center_y, trace_blue_bcd, nx)
    y_true_r = simulator_spine_y(center_y, trace_red_bcd, nx)
    rng = np.random.default_rng(seed)
    blue = search_best_params_one_arm(
        blue_image, center_y, y_true_b, rng=rng, **search_kw
    )
    red = search_best_params_one_arm(
        red_image, center_y, y_true_r, rng=rng, **search_kw
    )
    comb = float(
        combined_arm_residuals_apall(
            find_trace_spine_y(blue_image, center_y, trace_params=blue.params),
            y_true_b,
            find_trace_spine_y(red_image, center_y, trace_params=red.params),
            y_true_r,
        ).mean()
    )
    return {
        "center_y": center_y,
        "blue": {"params": blue.params.to_json_dict(), "norm": blue.norm, "residual": blue.residual},
        "red": {"params": red.params.to_json_dict(), "norm": red.norm, "residual": red.residual},
        "combined_residual": comb,
    }


def load_trace_param_cache(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    with p.open() as f:
        return json.load(f)


def save_trace_param_cache(cache: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        json.dump(cache, f, indent=2)


def obs_key_from_row(row) -> str:
    import re

    m = re.search(r"obs(\d+)", str(row.get("blue_image", "")))
    if m:
        return f"obs{int(m.group(1)):04d}"
    return str(row.name)
