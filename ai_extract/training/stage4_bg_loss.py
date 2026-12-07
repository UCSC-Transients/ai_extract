"""Stage 4 training loss: galaxy-aperture block-residual bg + sky-line RMS ratio + aux bg terms."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from ai_extract.training.bg_aperture_metrics import bg_ap_metrics_pair
from ai_extract.training.sky_line_metrics import (
    sky_line_peak_indices_blue,
    sky_line_peak_indices_red,
    sky_line_rms_ratio_loss,
)
from ai_extract.training.stage4_bg_aux_loss import DEFAULT_MIN_BAND_PX
from ai_extract.training.stage4_extraction import (
    extract_spectrum_pair,
    load_arm_fits_2d,
    load_truth_spectra,
    project_bg_sample,
)
from ai_extract.training.truth_geometry import TruthGeometry


@dataclass(frozen=True)
class Stage4LossWeights:
    """Trainable terms: galaxy block-residual + optional sky ratio + bg HF + band width."""

    gal_ap: float = 1.0
    sky_line_ratio: float = 0.0
    bg_hf_roughness: float = 10.0
    bg_center_column: float = 1.0
    bg_band_width: float = 0.0
    min_band_px: float = DEFAULT_MIN_BAND_PX
    robust_shape: bool = False
    huber_delta_sigma: float = 3.0
    center_col_block_detrend: int = 0
    center_col_detrend_spatial: bool = False


class Stage4ScalarResult(NamedTuple):
    total: float
    gal_ap_shape_loss: float
    sky_line_ratio_loss: float
    sky_line_ratio: float
    bg_full_mse: float
    gal_ap_mse: float
    gal_ap_bias: float
    gal_ap_block_residual: float
    gal_ap_cosine: float
    gal_ap_sn_leak: float
    gal_ap_gal_amp_max: float
    bg_hf_roughness: float
    bg_center_column_loss: float
    bg_band_width_penalty: float
    band_lo_px: float
    band_hi_px: float


def np_finite(x: float) -> bool:
    import math

    return math.isfinite(x)


def weighted_stage4_total(
    gal_ap_shape_loss: float,
    sky_line_ratio_loss: float,
    bg_hf_roughness: float,
    bg_center_column_loss: float,
    bg_band_width_penalty: float,
    weights: Stage4LossWeights,
) -> float:
    total = weights.gal_ap * gal_ap_shape_loss
    if np_finite(sky_line_ratio_loss):
        total += weights.sky_line_ratio * sky_line_ratio_loss
    if np_finite(bg_hf_roughness):
        total += weights.bg_hf_roughness * bg_hf_roughness
    if np_finite(bg_center_column_loss):
        total += weights.bg_center_column * bg_center_column_loss
    if np_finite(bg_band_width_penalty):
        total += weights.bg_band_width * bg_band_width_penalty
    return float(total)


def stage4_scalar_loss(
    *,
    root: str,
    row,
    geom: TruthGeometry,
    width_px: float,
    b_sample: list[float],
    sky_spectrum_path: str,
    weights: Stage4LossWeights | None = None,
    include_sky_line_ratio: bool = True,
) -> Stage4ScalarResult:
    """
    Scalar loss and diagnostics for one frame.

    ``gal_ap_shape_loss`` = block residual (trainable shape term).
    ``bg_hf_roughness`` / ``bg_band_width_penalty`` complement shape loss.
    """
    w = weights or Stage4LossWeights()
    b_proj = project_bg_sample(width_px, b_sample)
    bimg = load_arm_fits_2d(root, row, "blue", column_skysub=False)
    rimg = load_arm_fits_2d(root, row, "red", column_skysub=False)
    nx_b, nx_r = bimg.shape[1], rimg.shape[1]
    metrics = bg_ap_metrics_pair(
        blue_img=bimg,
        red_img=rimg,
        trace_blue=geom.spine_blue(nx_b),
        trace_red=geom.spine_red(nx_r),
        center_blue=geom.center_blue,
        center_red=geom.center_red,
        tp_blue=geom.tp_blue,
        tp_red=geom.tp_red,
        b_sample=b_proj,
        width_px=width_px,
        data_root=root,
        row=row,
        legendre_blue=geom.legendre_blue,
        legendre_red=geom.legendre_red,
        sky_spectrum_path=sky_spectrum_path,
        robust_shape=bool(w.robust_shape),
        huber_delta_sigma=float(w.huber_delta_sigma),
        min_band_px=float(w.min_band_px),
        center_col_block_detrend=int(w.center_col_block_detrend),
        center_col_detrend_spatial=bool(w.center_col_detrend_spatial),
    )
    nan = float("nan")
    gal_loss = float(metrics.get("gal_ap_shape_loss", nan))
    gal_mse = float(metrics.get("gal_ap_mse", nan))
    gal_bias = float(metrics.get("gal_ap_bias", nan))
    gal_block = float(metrics.get("gal_ap_block_residual", nan))
    gal_cosine = float(metrics.get("gal_ap_shape", nan))
    sn_leak = float(metrics.get("gal_ap_sn_leak", nan))
    gal_amp_max = float(metrics.get("gal_ap_gal_amp_max", nan))
    bg_full = float(metrics.get("bg_full_mse", nan))
    bg_hf = float(metrics.get("bg_hf_roughness", nan))
    bg_center_col = float(metrics.get("bg_center_column_loss", nan))
    band_pen = float(metrics.get("bg_band_width_penalty", nan))
    band_lo = float(metrics.get("band_lo_px", nan))
    band_hi = float(metrics.get("band_hi_px", nan))

    if not np_finite(gal_loss):
        return Stage4ScalarResult(
            float("inf"), nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan
        )

    ratio_loss = nan
    ratio_mean = nan
    if include_sky_line_ratio:
        try:
            truth_b, truth_r = load_truth_spectra(root, row)
            b_spec, _, r_spec, _ = extract_spectrum_pair(
                root,
                row,
                geom=geom,
                width_px=width_px,
                b_sample=b_proj,
                verbose=False,
            )
            peaks_b = sky_line_peak_indices_blue(nx_b, sky_spectrum_path)
            peaks_r = sky_line_peak_indices_red(nx_r, sky_spectrum_path)
            losses: list[float] = []
            ratios: list[float] = []
            for spec, truth, peaks in (
                (b_spec, truth_b, peaks_b),
                (r_spec, truth_r, peaks_r),
            ):
                loss, ratio = sky_line_rms_ratio_loss(spec, truth, peaks)
                if np_finite(loss):
                    losses.append(loss)
                if np_finite(ratio):
                    ratios.append(ratio)
            if losses:
                ratio_loss = float(sum(losses) / len(losses))
            if ratios:
                ratio_mean = float(sum(ratios) / len(ratios))
        except Exception:
            ratio_loss = nan
            ratio_mean = nan

    total = weighted_stage4_total(gal_loss, ratio_loss, bg_hf, bg_center_col, band_pen, w)
    return Stage4ScalarResult(
        total,
        gal_loss,
        ratio_loss,
        ratio_mean,
        bg_full,
        gal_mse,
        gal_bias,
        gal_block,
        gal_cosine,
        sn_leak,
        gal_amp_max,
        bg_hf,
        bg_center_col,
        band_pen,
        band_lo,
        band_hi,
    )


def finite_diff_bsample_stage4_loss(
    b_pred: torch.Tensor,
    *,
    root: str,
    row,
    geom: TruthGeometry,
    width_px: float,
    sky_spectrum_path: str,
    eps: float = 0.5,
    weights: Stage4LossWeights | None = None,
    include_sky_line_ratio: bool = True,
) -> tuple[torch.Tensor, Stage4ScalarResult]:
    """
    ``sum_i (dL/db_i) * b_pred_i`` with forward-difference probes through apall.

    Returns ``(loss_tensor, L0 diagnostics)`` so training need not run a sixth full
    ``stage4_scalar_loss`` only for logging.
    """
    w = weights or Stage4LossWeights()
    b_flat = b_pred.reshape(-1)
    if b_flat.numel() != 4:
        raise ValueError(f"expected 4 b_sample values, got shape {tuple(b_pred.shape)}")
    b0 = [float(x) for x in b_flat.detach().cpu().tolist()]
    l0 = stage4_scalar_loss(
        root=root,
        row=row,
        geom=geom,
        width_px=width_px,
        b_sample=project_bg_sample(width_px, b0),
        sky_spectrum_path=sky_spectrum_path,
        weights=w,
        include_sky_line_ratio=include_sky_line_ratio,
    )
    L0 = l0.total
    grad = torch.zeros(4, device=b_pred.device, dtype=b_pred.dtype)
    for i in range(4):
        bp = list(b0)
        bp[i] = float(bp[i]) + float(eps)
        L1 = stage4_scalar_loss(
            root=root,
            row=row,
            geom=geom,
            width_px=width_px,
            b_sample=project_bg_sample(width_px, bp),
            sky_spectrum_path=sky_spectrum_path,
            weights=w,
            include_sky_line_ratio=include_sky_line_ratio,
        ).total
        if np_finite(L1) and np_finite(L0):
            grad[i] = (L1 - L0) / float(eps)
    return (grad.detach() * b_flat).sum(), l0
