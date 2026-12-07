"""Per-spectrum percentile gates on dispersion residuals (center or trace spines)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class ResidualGateSpec:
    """Per-spectrum: fraction of column residuals below threshold."""

    t80_px: float = 0.2
    t90_px: float = 0.3
    t95_px: float = 1.0
    t100_px: float = 2.0
    frac80: float = 0.80
    frac90: float = 0.90
    frac95: float = 0.95
    # 100% gate: all columns strictly below t100_px


@dataclass
class SpectrumGateResult:
    obs_tag: str
    val_idx: int
    base_idx: int
    n_cols: int
    max_residual: float
    frac_below_0_2: float
    frac_below_0_3: float
    frac_below_1_0: float
    fail_80: bool
    fail_90: bool
    fail_95: bool
    fail_100: bool
    residuals: np.ndarray = field(repr=False)
    y_true: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)
    y_true_b: np.ndarray | None = field(default=None, repr=False)
    y_pred_b: np.ndarray | None = field(default=None, repr=False)
    y_true_r: np.ndarray | None = field(default=None, repr=False)
    y_pred_r: np.ndarray | None = field(default=None, repr=False)
    center_y: float = 0.0
    center_pred: float = 0.0


def check_spectrum_residuals(
    residuals: np.ndarray,
    spec: ResidualGateSpec,
    *,
    obs_tag: str = "",
    val_idx: int = -1,
    base_idx: int = -1,
    y_true: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
    **extra,
) -> SpectrumGateResult:
    r = np.asarray(residuals, dtype=np.float64).ravel()
    r = np.where(np.isfinite(r), np.abs(r), np.inf)
    if r.size == 0:
        raise ValueError("empty residuals")
    f02 = float(np.mean(r < spec.t80_px))
    f03 = float(np.mean(r < spec.t90_px))
    f10 = float(np.mean(r < spec.t95_px))
    fail_80 = f02 < spec.frac80
    fail_90 = f03 < spec.frac90
    fail_95 = f10 < spec.frac95
    fail_100 = bool(np.any(r >= spec.t100_px))
    return SpectrumGateResult(
        obs_tag=obs_tag,
        val_idx=val_idx,
        base_idx=base_idx,
        n_cols=int(r.size),
        max_residual=float(np.max(r)),
        frac_below_0_2=f02,
        frac_below_0_3=f03,
        frac_below_1_0=f10,
        fail_80=fail_80,
        fail_90=fail_90,
        fail_95=fail_95,
        fail_100=fail_100,
        residuals=r,
        y_true=np.asarray(y_true if y_true is not None else r),
        y_pred=np.asarray(y_pred if y_pred is not None else r),
        **extra,
    )


@dataclass
class ResidualGateReport:
    n_spectra: int
    n_outliers_80: int
    n_outliers_90: int
    n_outliers_95: int
    n_outliers_100: int
    pooled_p80: float
    pooled_p90: float
    pooled_p95: float
    pooled_max: float
    pass_80: bool
    pass_90: bool
    pass_95: bool
    pass_100: bool
    pass_all: bool
    spectra: list[SpectrumGateResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("spectra", None)
        d["outliers_80"] = [s.obs_tag for s in self.spectra if s.fail_80]
        d["outliers_90"] = [s.obs_tag for s in self.spectra if s.fail_90]
        return d


def summarize_gate_results(
    results: list[SpectrumGateResult],
    spec: ResidualGateSpec,
) -> ResidualGateReport:
    pooled = np.concatenate([s.residuals for s in results]) if results else np.array([], dtype=np.float64)
    n80 = sum(1 for s in results if s.fail_80)
    n90 = sum(1 for s in results if s.fail_90)
    n95 = sum(1 for s in results if s.fail_95)
    n100 = sum(1 for s in results if s.fail_100)
    if pooled.size:
        p80, p90, p95, pmax = (
            float(np.percentile(pooled, 80, method="nearest")),
            float(np.percentile(pooled, 90, method="nearest")),
            float(np.percentile(pooled, 95, method="nearest")),
            float(np.max(pooled)),
        )
    else:
        p80 = p90 = p95 = pmax = float("inf")
    pass_80 = n80 == 0 and (pooled.size > 0 and p80 < spec.t80_px)
    pass_90 = n90 == 0 and (pooled.size > 0 and p90 < spec.t90_px)
    pass_95 = n95 == 0 and (pooled.size > 0 and p95 < spec.t95_px)
    pass_100 = n100 == 0 and (pooled.size > 0 and pmax < spec.t100_px)
    return ResidualGateReport(
        n_spectra=len(results),
        n_outliers_80=n80,
        n_outliers_90=n90,
        n_outliers_95=n95,
        n_outliers_100=n100,
        pooled_p80=p80,
        pooled_p90=p90,
        pooled_p95=p95,
        pooled_max=pmax,
        pass_80=pass_80,
        pass_90=pass_90,
        pass_95=pass_95,
        pass_100=pass_100,
        pass_all=pass_80 and pass_90 and pass_95 and pass_100,
        spectra=results,
    )
