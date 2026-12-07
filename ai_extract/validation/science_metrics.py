"""Accepted extraction gates; no absolute-flux-calibration acceptance score."""
from __future__ import annotations

import numpy as np


def relative_flux_error(extracted, reference, *, bin_pixels: int = 1) -> dict:
    """Worst relative error after one scalar normalization over the complete range.

    Binning must be selected before evaluation. No fitted offset, independently
    scaled arm, excluded sky line, or silently discarded bad bin is permitted.
    Zero/nonfinite reference bins make the criterion unavailable (not passing).
    Noise-aware benchmarking must separately record reference uncertainties.
    """
    ext, ref = np.asarray(extracted, dtype=float), np.asarray(reference, dtype=float)
    if ext.ndim != 1 or ext.shape != ref.shape or not ext.size or bin_pixels < 1:
        raise ValueError("Equal nonempty 1D spectra and positive bin_pixels required")
    starts = np.arange(0, ext.size, bin_pixels)
    e, r = np.add.reduceat(ext, starts), np.add.reduceat(ref, starts)
    valid = np.isfinite(e).all() and np.isfinite(r).all() and np.all(np.abs(r) > 0)
    if not valid:
        return {"available": False, "pass": False, "max_relative_error": None,
                "reason": "nonfinite or zero-reference wavelength bin"}
    scale = float(np.dot(e, r) / np.dot(r, r))
    if scale <= 0:
        return {"available": False, "pass": False, "max_relative_error": None,
                "reason": "nonpositive global normalization"}
    residual = np.abs((e/scale-r)/r)
    worst = float(residual.max())
    return {"available": True, "pass": worst < .05, "max_relative_error": worst,
            "global_scale": scale, "bin_pixels": bin_pixels, "n_bins": len(r),
            "relative_error_by_bin": residual.tolist()}


def host_contamination(residual_host, true_target) -> float:
    """Integrated absolute residual host / integrated absolute true target flux.

    Both arrays must use the same extraction weights and detector-flux units.
    Absolute values prevent over/undersubtracted host regions from cancelling.
    This requires independently known components, e.g. a synthetic benchmark.
    """
    host, target = np.asarray(residual_host, dtype=float), np.asarray(true_target, dtype=float)
    if host.shape != target.shape or host.ndim != 1 or not host.size:
        raise ValueError("Host and target spectra must have identical 1D shapes")
    if not np.isfinite(host).all() or not np.isfinite(target).all() or np.abs(target).sum() <= 0:
        return float("inf")
    return float(np.abs(host).sum()/np.abs(target).sum())


def population_gates(records: list[dict]) -> dict:
    """Evaluate fixed gates without excluding failed or wrong-target cases.

    Each record supplies success, correct_target, human_extractable, relative_pass,
    and contamination. Human-unextractable cases are reported separately.
    """
    if not records:
        return {"pass": False, "reason": "empty benchmark", "n": 0}
    human = [r for r in records if r["human_extractable"]]
    failures = sum(not r["success"] for r in human)
    wrong = sum(r["success"] and not r["correct_target"] for r in records)
    contaminated = sum(not r["success"] or not np.isfinite(r["contamination"])
                       or r["contamination"] > .05 for r in records)
    fail_rate = failures/len(human) if human else None
    contam_rate = contaminated/len(records)
    relative_ok = all(r["success"] and r["relative_pass"] for r in records)
    return {"n": len(records), "n_human_extractable": len(human),
            "n_human_unextractable": len(records)-len(human),
            "n_both_failed": sum(not r["success"] and not r["human_extractable"] for r in records),
            "failure_rate": fail_rate, "wrong_objects": wrong,
            "contamination_above_5pct_fraction": contam_rate,
            "relative_flux_pass": relative_ok,
            "pass": bool(relative_ok and contam_rate < .1 and fail_rate is not None
                         and fail_rate < .02 and wrong == 0)}
