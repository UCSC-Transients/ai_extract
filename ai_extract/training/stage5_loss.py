"""Stage 5 training loss: SN spectrum shape + flux vs fixed truth (FD on aperture)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ai_extract.training.galaxy_aperture import load_gal_ap_truth
from ai_extract.training.sky_line_metrics import (
    sky_line_peak_indices_blue,
    sky_line_peak_indices_red,
)
from ai_extract.training.sn_spectrum_aperture_loss import sn_spectrum_pair_loss, stage5_skip_sample
from ai_extract.training.stage4_extraction import load_truth_spectra
from ai_extract.training.stage5_extraction import extract_spectrum_pair_stage5, seeing_pix_from_row
from ai_extract.training.truth_geometry import TruthGeometry


@dataclass(frozen=True)
class Stage5LossWeights:
    shape: float = 1.0
    flux: float = 0.25
    robust_shape: bool = False
    huber_delta_sigma: float = 3.0


def np_finite(x: float) -> bool:
    import math

    return math.isfinite(x)


def stage5_scalar_loss(
    *,
    root: str,
    row,
    geom: TruthGeometry,
    ap_low_px: float,
    ap_high_px: float,
    b_sample: list[float],
    sky_spectrum_path: str,
    weights: Stage5LossWeights | None = None,
) -> tuple[float, float, float, float, bool]:
    """
    Returns ``(L_total, L_shape, L_flux, flux_ratio, flux_skipped)``.
    """
    from astropy.io import fits

    from ai_extract.training.stage4_extraction import resolve_mixed_id_path

    w = weights or Stage5LossWeights()
    try:
        b_spec, _, r_spec, _ = extract_spectrum_pair_stage5(
            root,
            row,
            geom=geom,
            ap_low_px=float(ap_low_px),
            ap_high_px=float(ap_high_px),
            b_sample=b_sample,
            seeing_fwhm_pix=seeing_pix_from_row(row),
        )
        truth_b, truth_r = load_truth_spectra(root, row)
        blue_fits = resolve_mixed_id_path(root, str(row["blue_image"]))
        nx_b = int(fits.getdata(blue_fits).shape[1])
        red_fits = resolve_mixed_id_path(root, str(row["red_image"]))
        nx_r = int(fits.getdata(red_fits).shape[1])
        peaks_b = sky_line_peak_indices_blue(nx_b, sky_spectrum_path)
        peaks_r = sky_line_peak_indices_red(nx_r, sky_spectrum_path)
        gal_b = gal_r = None
        try:
            if row.get("blue_gal_ap_truth"):
                gal_b = load_gal_ap_truth(root, str(row["blue_gal_ap_truth"]))
        except (KeyError, TypeError, FileNotFoundError):
            pass
        try:
            if row.get("red_gal_ap_truth"):
                gal_r = load_gal_ap_truth(root, str(row["red_gal_ap_truth"]))
        except (KeyError, TypeError, FileNotFoundError):
            pass
        metrics = sn_spectrum_pair_loss(
            blue_ext=b_spec,
            red_ext=r_spec,
            blue_truth=truth_b,
            red_truth=truth_r,
            peaks_blue=peaks_b,
            peaks_red=peaks_r,
            gal_ap_blue=gal_b,
            gal_ap_red=gal_r,
            shape_weight=w.shape,
            flux_weight=w.flux,
            robust_shape=w.robust_shape,
            huber_delta_sigma=w.huber_delta_sigma,
        )
        skip = stage5_skip_sample(metrics)
        return (
            float(metrics["L_total"]),
            float(metrics["L_shape"]),
            float(metrics["L_flux"]),
            float(metrics["flux_ratio"])
            if np_finite(float(metrics["flux_ratio"]))
            else float("nan"),
            skip,
        )
    except Exception:
        return float("inf"), float("nan"), float("nan"), float("nan"), True


def finite_diff_aperture_stage5_loss(
    ap_low: torch.Tensor,
    ap_high: torch.Tensor,
    *,
    root: str,
    row,
    geom: TruthGeometry,
    b_sample: list[float],
    sky_spectrum_path: str,
    eps: float = 0.1,
    weights: Stage5LossWeights | None = None,
    fd_metric: str = "total",
) -> torch.Tensor:
    """``grad_ap_low * ap_low + grad_ap_high * ap_high`` via forward differences."""
    w = weights or Stage5LossWeights()
    al0 = float(ap_low.detach().cpu().item())
    ah0 = float(ap_high.detach().cpu().item())
    eps_al = max(0.05, min(float(eps), 0.25 * max(al0, 1e-3)))
    eps_ah = max(0.05, min(float(eps), 0.25 * max(ah0, 1e-3)))

    def _metric(ap_l: float, ap_h: float) -> float:
        total, l_shape, _, _, skip = stage5_scalar_loss(
            root=root,
            row=row,
            geom=geom,
            ap_low_px=ap_l,
            ap_high_px=ap_h,
            b_sample=b_sample,
            sky_spectrum_path=sky_spectrum_path,
            weights=w,
        )
        if skip:
            return float("inf")
        if fd_metric == "shape":
            return float(l_shape) if np_finite(l_shape) else float("inf")
        return float(total) if np_finite(total) else float("inf")

    L0 = _metric(al0, ah0)
    grad_al = torch.tensor(0.0, device=ap_low.device, dtype=ap_low.dtype)
    grad_ah = torch.tensor(0.0, device=ap_high.device, dtype=ap_high.dtype)
    L1 = _metric(al0 + eps_al, ah0)
    if np_finite(L1) and np_finite(L0):
        grad_al = torch.tensor((L1 - L0) / eps_al, device=ap_low.device, dtype=ap_low.dtype)
    L1 = _metric(al0, ah0 + eps_ah)
    if np_finite(L1) and np_finite(L0):
        grad_ah = torch.tensor((L1 - L0) / eps_ah, device=ap_high.device, dtype=ap_high.dtype)
    return grad_al.detach() * ap_low + grad_ah.detach() * ap_high
