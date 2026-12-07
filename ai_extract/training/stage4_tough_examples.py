"""Stage 4 — identify / augment background-sensitive training examples."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ai_extract.batch_generate_spectra import REPO_ROOT, generate_trace_coefficients, select_random_file
from ai_extract.synthetic.generate import generate_observation_pair


@dataclass
class ToughExampleCriteria:
    """Score >= ``min_score`` marks an example as tough (background placement matters)."""

    min_score: float = 2.0
    sn_gal_ratio_galaxy: float = 0.12
    sn_gal_ratio_host: float = 0.35
    gal_sep_host_px: float = 5.0
    sky_ratio_percentile: float = 75.0
    trace_curvature_sum: float = 2.5
    scenario_galaxy_substr: str = "galaxy"


@dataclass
class ToughExampleSummary:
    n_total: int
    n_tough: int
    n_galaxy: int
    n_gal_brighter: int
    n_curved_sky: int
    n_host_gradient: int
    indices: list[int]
    scores: dict[int, float]
    reasons: dict[int, str]


def _gal_sep(row) -> float:
    if "gal_sep" in row.index and pd.notna(row.get("gal_sep")):
        return float(row["gal_sep"])
    if "sn_pos" in row.index and "gal_pos" in row.index:
        return abs(float(row["sn_pos"]) - float(row["gal_pos"]))
    return 0.0


def _trace_curvature(row) -> float:
    keys = ("trace_b_c", "trace_b_d", "trace_r_c", "trace_r_d")
    vals = [abs(float(row[k])) for k in keys if k in row.index and pd.notna(row.get(k))]
    return float(sum(vals)) if vals else 0.0


def tough_score_row(row, *, sky_p75: float) -> tuple[float, list[str]]:
    """Higher score → background regions more likely to affect extraction."""
    reasons: list[str] = []
    score = 0.0
    scenario = str(row.get("scenario", ""))
    sn_gal = float(row.get("sn_gal_ratio", 1.0))
    sky = float(row.get("sky_ratio", 1.0))
    gal_sep = _gal_sep(row)
    curv = _trace_curvature(row)
    crit = ToughExampleCriteria()

    if crit.scenario_galaxy_substr in scenario.lower():
        score += 3.0
        reasons.append("galaxy_scenario")
    if sn_gal < crit.sn_gal_ratio_galaxy:
        score += 2.5
        reasons.append("gal_brighter")
    if gal_sep > crit.gal_sep_host_px and sn_gal < crit.sn_gal_ratio_host:
        score += 2.0
        reasons.append("host_gradient")
    if sky >= sky_p75:
        score += 1.5
        reasons.append("curved_sky")
    if curv >= crit.trace_curvature_sum:
        score += 1.0
        reasons.append("trace_curve")
    return score, reasons


def annotate_labels_df(labels: pd.DataFrame, criteria: ToughExampleCriteria | None = None) -> pd.DataFrame:
    """Add ``gal_sep``, ``tough_score``, ``tough``, ``tough_reason`` columns."""
    criteria = criteria or ToughExampleCriteria()
    lab = labels.copy()
    if "gal_sep" not in lab.columns and "sn_pos" in lab.columns and "gal_pos" in lab.columns:
        lab["gal_sep"] = (lab["sn_pos"] - lab["gal_pos"]).abs()
    sky_p75 = float(lab["sky_ratio"].quantile(criteria.sky_ratio_percentile / 100.0)) if "sky_ratio" in lab.columns else 1.0
    scores, flags, reason_strs = [], [], []
    for _, row in lab.iterrows():
        sc, rs = tough_score_row(row, sky_p75=sky_p75)
        scores.append(sc)
        flags.append(sc >= criteria.min_score)
        reason_strs.append("|".join(rs) if rs else "")
    lab["tough_score"] = scores
    lab["tough"] = flags
    lab["tough_reason"] = reason_strs
    return lab


def tough_indices_for_dataset(
    labels: pd.DataFrame,
    valid_indices: list[int],
    criteria: ToughExampleCriteria | None = None,
) -> ToughExampleSummary:
    criteria = criteria or ToughExampleCriteria()
    lab = annotate_labels_df(labels, criteria)
    idxs, scores, reasons = [], {}, {}
    for bi in valid_indices:
        row = lab.iloc[int(bi)]
        if bool(row["tough"]):
            idxs.append(int(bi))
            scores[int(bi)] = float(row["tough_score"])
            reasons[int(bi)] = str(row["tough_reason"])
    n_gal = sum(1 for r in reasons.values() if "galaxy_scenario" in r)
    n_gb = sum(1 for r in reasons.values() if "gal_brighter" in r)
    n_sky = sum(1 for r in reasons.values() if "curved_sky" in r)
    n_host = sum(1 for r in reasons.values() if "host_gradient" in r)
    return ToughExampleSummary(
        n_total=len(valid_indices),
        n_tough=len(idxs),
        n_galaxy=n_gal,
        n_gal_brighter=n_gb,
        n_curved_sky=n_sky,
        n_host_gradient=n_host,
        indices=idxs,
        scores=scores,
        reasons=reasons,
    )


def sample_weight_for_index(
    base_idx: int,
    summary: ToughExampleSummary,
    *,
    tough_weight: float = 4.0,
) -> float:
    if base_idx in summary.scores:
        sc = summary.scores[base_idx]
        return float(tough_weight) * (1.0 + 0.15 * sc)
    return 1.0


def _max_obs_index(labels: pd.DataFrame) -> int:
    mx = 0
    for col in ("blue_image",):
        if col not in labels.columns:
            continue
        for p in labels[col].astype(str):
            m = re.search(r"obs(\d+)", p)
            if m:
                mx = max(mx, int(m.group(1)))
    return mx


def generate_tough_observation_batch(
    n: int,
    output_dir: str,
    *,
    sn_dir: str = "sn_input",
    gal_dir: str = "gal_input",
    seed: int | None = None,
    start_index: int | None = None,
    append: bool = True,
) -> pd.DataFrame:
    """
    Synthetic obs biased toward galaxy hosts + tilted night sky (background-sensitive).
    """
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(output_dir, "spectra"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "truth_spectra"), exist_ok=True)

    labels_path = os.path.join(output_dir, "spectra", "labels.csv")
    if start_index is None:
        start_index = 1
        if append and os.path.isfile(labels_path):
            start_index = _max_obs_index(pd.read_csv(labels_path)) + 1

    sky_path = os.path.join(REPO_ROOT, "licksky.txt")
    blue_sens = os.path.join(REPO_ROOT, "blue_sens.txt")
    red_sens = os.path.join(REPO_ROOT, "red_sens.txt")
    rows = []

    for i in range(n):
        obs_index = start_index + i
        sn_file = select_random_file(sn_dir)
        gal_file = select_random_file(gal_dir)
        sn_pos = float(rng.uniform(72.0, 88.0))
        # SN on bright host: galaxy peak offset 4–14 px from SN
        gal_pos = float(np.clip(sn_pos + rng.uniform(4.0, 14.0) * rng.choice([-1.0, 1.0]), 5.0, 155.0))
        fudge = 12.822
        params = {
            "sn_pos": sn_pos,
            "gal_pos": gal_pos,
            "sn_scale": float(rng.uniform(200.0, 800.0)),
            "seeing": float(rng.uniform(1.8, 2.8)),
            "gal_width": float(rng.uniform(12.0, 22.0)),
            "sn_gal_ratio": float(10 ** rng.uniform(-2.2, -0.4)),
            "sky_ratio": float(10 ** rng.uniform(0.3, 2.2)),
            "snr": float(10 ** rng.uniform(0.2, 1.2)),
            "y_size": 160,
            "x_size": 1200,
            "blue_sens": blue_sens,
            "red_sens": red_sens,
            "blue_wstart": 3500.0,
            "blue_wend": 5550.0,
            "red_wstart": 5500.0,
            "red_wend": 9400.0,
        }
        trace_blue = generate_trace_coefficients(rng)
        trace_red = generate_trace_coefficients(rng)
        for trc in (trace_blue, trace_red):
            trc["trace_c"] = float(np.clip(trc["trace_c"] + rng.uniform(-1.0, 1.0), -2.5, 2.5))
            trc["trace_d"] = float(np.clip(trc["trace_d"] + rng.uniform(-0.8, 0.8), -2.0, 2.0))

        pair = generate_observation_pair(
            index=obs_index,
            sn_path=sn_file,
            gal_path=gal_file,
            sky_path=sky_path,
            output_dir=output_dir,
            params=params,
            trace_blue=trace_blue,
            trace_red=trace_red,
            rng=rng,
        )
        rows.append(pair.row)

    new_df = pd.DataFrame(rows)
    if append and os.path.isfile(labels_path):
        prev = pd.read_csv(labels_path)
        out = pd.concat([prev, new_df], ignore_index=True)
    else:
        out = new_df
    out.to_csv(labels_path, index=False)
    params_df = out[["blue_image", "red_image", "center_y", "seeing_arcsec"]].copy()
    params_df.to_csv(os.path.join(output_dir, "input_params.csv"), index=False)
    return new_df


def ensure_minimum_tough_examples(
    data_root: str | Path,
    valid_indices: list[int],
    labels: pd.DataFrame,
    *,
    min_tough: int = 80,
    min_fraction: float = 0.25,
    generate_batch: int = 40,
    seed: int = 42,
) -> tuple[ToughExampleSummary, int]:
    """
    If tough count is below ``min_tough`` or fraction of train pool, append synthetic tough obs.

    Returns updated summary and number of observations generated.
    """
    root = Path(data_root)
    summary = tough_indices_for_dataset(labels, valid_indices)
    need_frac = int(np.ceil(min_fraction * len(valid_indices)))
    target = max(min_tough, need_frac)
    n_gen = 0
    if summary.n_tough >= target:
        return summary, n_gen

    deficit = target - summary.n_tough
    n_gen = max(deficit, generate_batch)
    print(
        f"Stage 4: {summary.n_tough}/{len(valid_indices)} tough examples "
        f"(target {target}); generating {n_gen} synthetic tough obs",
        flush=True,
    )
    generate_tough_observation_batch(
        n_gen,
        str(root),
        seed=seed,
        append=True,
    )
    return summary, n_gen


def save_tough_manifest(path: str | Path, summary: ToughExampleSummary, extra: dict | None = None) -> None:
    payload = {
        "n_total": summary.n_total,
        "n_tough": summary.n_tough,
        "indices": summary.indices,
        "scores": {str(k): v for k, v in summary.scores.items()},
        "reasons": {str(k): v for k, v in summary.reasons.items()},
        "n_galaxy": summary.n_galaxy,
        "n_gal_brighter": summary.n_gal_brighter,
        "n_curved_sky": summary.n_curved_sky,
        "n_host_gradient": summary.n_host_gradient,
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
