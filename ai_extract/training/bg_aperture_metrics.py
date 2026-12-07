"""1px-aperture fitted background vs synthetic truth; galaxy shape loss after sky subtract."""
from __future__ import annotations

import numpy as np

from ai_extract.training.bg_sample_constraints import project_bg_sample
from ai_extract.training.galaxy_aperture import (
    GAL_AP_TRUTH_WIDTH_PX,
    aperture_flux_2d,
    load_bg_truth_2d,
    load_bg_truth_aperture_1d,
    load_gal_ap_truth,
    simulator_trace_pair_from_row,
)
from ai_extract.training.galaxy_aperture_shape_loss import gal_ap_shape_metrics
from ai_extract.training.stage4_bg_aux_loss import (
    DEFAULT_MIN_BAND_PX,
    bg_band_width_penalty,
    bg_hf_roughness_loss,
)
from ai_extract.training.stage4_bg_center_column_loss import bg_center_column_loss_detail
from ai_extract.training.synthetic_bg_truth import forward_bg_truth_1d
from ai_extract.training.sky_line_metrics import (
    sky_line_peak_indices_blue,
    sky_line_peak_indices_red,
)
from ai_extract.training.stage4_extraction import load_truth_spectra, project_bg_sample as project_bg_sample_sym, trace_params_to_apall_dict
from ai_extract.utils.simple_apall import fit_background


def _fit_bg_2d_and_aperture_flux(
    image: np.ndarray,
    trace_y: np.ndarray,
    *,
    center_px: float,
    width_px: float,
    b_sample: list[float],
    tp,
    nx: int | None = None,
    legendre_bcd: tuple[float, float, float] | None = None,
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Single ``fit_background`` call → (bg_2d, 1D aperture flux, apall params)."""
    if nx is None:
        nx = int(image.shape[1])
    params = trace_params_to_apall_dict(
        tp,
        center_px=float(center_px),
        width_px=float(width_px),
        b_sample=b_sample,
        nx=nx,
        legendre_bcd=legendre_bcd,
    )
    bg_2d = fit_background(np.asarray(image, dtype=np.float64), np.asarray(trace_y, dtype=np.float64), params)
    ext_1d = aperture_flux_2d(
        bg_2d,
        trace_y,
        width_px,
        ap_low=ap_low_px,
        ap_high=ap_high_px,
    )
    return bg_2d, ext_1d, params


def bg_aperture_flux_1d(
    image: np.ndarray,
    trace_y: np.ndarray,
    *,
    center_px: float,
    width_px: float,
    b_sample: list[float],
    tp,
    nx: int | None = None,
    legendre_bcd: tuple[float, float, float] | None = None,
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
) -> np.ndarray:
    """Horne sum of fitted 2D background in the SN aperture along ``trace_y``."""
    _, ext_1d, _ = _fit_bg_2d_and_aperture_flux(
        image,
        trace_y,
        center_px=center_px,
        width_px=width_px,
        b_sample=b_sample,
        tp=tp,
        nx=nx,
        legendre_bcd=legendre_bcd,
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
    )
    return ext_1d


def spectrum_mse(extracted: np.ndarray, truth: np.ndarray) -> float:
    e = np.asarray(extracted, dtype=np.float64).ravel()
    t = np.asarray(truth, dtype=np.float64).ravel()
    n = min(e.size, t.size)
    if n < 3:
        return float("nan")
    return float(np.mean((e[:n] - t[:n]) ** 2))


# Backward-compatible alias
bg_ap_mse = spectrum_mse


def _arm_galaxy_metrics(
    *,
    ext_bg: np.ndarray,
    data_root: str,
    row,
    arm: str,
    trace: np.ndarray,
    width_px: float,
    sn_truth: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
    robust_shape: bool = False,
    huber_delta_sigma: float = 3.0,
    bg_fit_2d: np.ndarray | None = None,
    science_2d: np.ndarray | None = None,
    apall_params: dict | None = None,
    center_col_block_detrend: int = 0,
    center_col_detrend_spatial: bool = False,
    sky_spectrum_path: str = "",
) -> dict:
    """Per-arm: full bg, sky-sub galaxy estimate, shape loss + MSE diagnostic."""
    bg_col = f"{arm}_bg_truth"
    gal_col = f"{arm}_gal_ap_truth"
    out: dict = {
        f"bg_full_mse_{arm}": float("nan"),
        f"gal_ap_mse_{arm}": float("nan"),
        f"gal_ap_block_residual_{arm}": float("nan"),
        f"gal_ap_shape_{arm}": float("nan"),
        f"gal_ap_bias_{arm}": float("nan"),
        f"gal_ap_shape_loss_{arm}": float("nan"),
        f"gal_ap_spurious_{arm}": float("nan"),
        f"gal_ap_sn_leak_{arm}": float("nan"),
        f"gal_ap_gal_amp_{arm}": float("nan"),
        f"bg_hf_roughness_{arm}": float("nan"),
        f"bg_center_column_loss_{arm}": float("nan"),
        f"_ext_bg_{arm}": ext_bg,
        f"_bg_fit_2d_{arm}": np.array([], dtype=np.float64),
        f"_center_col_detail_{arm}": None,
        f"_bg_truth_{arm}": np.array([], dtype=np.float64),
        f"_sky_ap_{arm}": np.array([], dtype=np.float64),
        f"_ext_gal_{arm}": np.array([], dtype=np.float64),
        f"_gal_truth_{arm}": np.array([], dtype=np.float64),
        f"_gal_residual_{arm}": np.array([], dtype=np.float64),
    }
    bg_rel = row.get(bg_col) if hasattr(row, "get") else None
    gal_rel = row.get(gal_col) if hasattr(row, "get") else None
    if bg_rel is None or gal_rel is None:
        return out
    bg_s = str(bg_rel).strip()
    gal_s = str(gal_rel).strip()
    if not bg_s or bg_s.lower() == "nan" or not gal_s or gal_s.lower() == "nan":
        return out
    try:
        bg_truth = load_bg_truth_aperture_1d(
            data_root,
            bg_s,
            trace,
            width_px,
            ap_low=ap_low_px,
            ap_high=ap_high_px,
        )
        gal_truth = load_gal_ap_truth(data_root, gal_s)
        n = min(ext_bg.size, bg_truth.size, gal_truth.size)
        if n < 3:
            return out
        ext_bg = ext_bg[:n]
        bg_truth = bg_truth[:n]
        gal_truth = gal_truth[:n]
        sky_ap = bg_truth - gal_truth
        ext_gal = ext_bg - sky_ap
        gal_residual = ext_gal - gal_truth
        block_res, bias, sn_leak, shape_loss, cosine_diag = gal_ap_shape_metrics(
            ext_gal,
            gal_truth,
            sn_truth=sn_truth,
            sky_ap=sky_ap,
            sky_line_peaks=sky_line_peaks,
            robust_shape=robust_shape,
            huber_delta_sigma=huber_delta_sigma,
        )
        gal_amp = float(np.max(np.abs(gal_truth)))
        out[f"bg_full_mse_{arm}"] = spectrum_mse(ext_bg, bg_truth)
        out[f"bg_hf_roughness_{arm}"] = bg_hf_roughness_loss(
            ext_bg,
            bg_truth,
            sky_ap=sky_ap,
            gal_truth=gal_truth,
            sky_line_peaks=sky_line_peaks,
        )
        out[f"gal_ap_mse_{arm}"] = spectrum_mse(gal_residual, np.zeros_like(gal_residual))
        out[f"gal_ap_block_residual_{arm}"] = float(block_res)
        out[f"gal_ap_shape_{arm}"] = float(cosine_diag)
        out[f"gal_ap_bias_{arm}"] = float(bias)
        out[f"gal_ap_shape_loss_{arm}"] = float(shape_loss)
        out[f"gal_ap_spurious_{arm}"] = float(sn_leak)
        out[f"gal_ap_sn_leak_{arm}"] = float(sn_leak)
        out[f"gal_ap_gal_amp_{arm}"] = gal_amp
        out[f"_ext_bg_{arm}"] = ext_bg
        out[f"_bg_truth_{arm}"] = bg_truth
        out[f"_sky_ap_{arm}"] = sky_ap
        out[f"_ext_gal_{arm}"] = ext_gal
        out[f"_gal_truth_{arm}"] = gal_truth
        out[f"_gal_residual_{arm}"] = gal_residual
        if bg_fit_2d is not None and science_2d is not None and apall_params is not None:
            try:
                truth_2d = load_bg_truth_2d(data_root, bg_s)
                forward = forward_bg_truth_1d(
                    data_root=data_root,
                    row=row,
                    arm=arm,
                    nx=int(trace.size),
                    sky_spectrum_path=sky_spectrum_path,
                )
                if forward is not None and truth_2d.shape == bg_fit_2d.shape:
                    detail = bg_center_column_loss_detail(
                        bg_fit_2d,
                        truth_2d,
                        trace,
                        science_2d,
                        apall_params,
                        forward,
                        sky_line_peaks=sky_line_peaks,
                        sky_ap=sky_ap,
                        gal_truth_ap=gal_truth,
                    )
                    out[f"bg_center_column_loss_{arm}"] = float(detail.arm_loss)
                    out[f"_bg_fit_2d_{arm}"] = np.asarray(bg_fit_2d, dtype=np.float64)
                    out[f"_bg_truth_2d_{arm}"] = np.asarray(truth_2d, dtype=np.float64)
                    out[f"_center_col_detail_{arm}"] = detail
                    out[f"_forward_bg_{arm}"] = forward
            except (OSError, FileNotFoundError, ValueError):
                pass
    except (OSError, FileNotFoundError):
        pass
    return out


def bg_ap_metrics_pair(
    *,
    blue_img: np.ndarray,
    red_img: np.ndarray,
    trace_blue: np.ndarray,
    trace_red: np.ndarray,
    center_blue: float,
    center_red: float,
    tp_blue,
    tp_red,
    b_sample: list[float],
    width_px: float,
    data_root: str,
    row,
    legendre_blue: tuple[float, float, float] | None = None,
    legendre_red: tuple[float, float, float] | None = None,
    sky_spectrum_path: str = "",
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
    robust_shape: bool = False,
    huber_delta_sigma: float = 3.0,
    min_band_px: float = DEFAULT_MIN_BAND_PX,
    center_col_block_detrend: int = 0,
    center_col_detrend_spatial: bool = False,
) -> dict[str, float]:
    """
    Fitted 1px-aperture background vs truth.

    Training loss is ``gal_ap_shape_loss`` (= block residual at the object
    aperture). ``gal_ap_mse``, ``gal_ap_shape`` (cosine), and ``gal_ap_sn_leak``
    are diagnostic only.
    """
    b_raw = [float(x) for x in b_sample]
    if ap_low_px is not None and ap_high_px is not None:
        al, ah = float(ap_low_px), float(ap_high_px)
        b_proj = project_bg_sample(al + ah, b_raw, ap_low_px=al, ap_high_px=ah)
    else:
        b_proj = project_bg_sample_sym(width_px, b_raw)
    nx_b = blue_img.shape[1]
    nx_r = red_img.shape[1]
    peaks_b: tuple[int, ...] = ()
    peaks_r: tuple[int, ...] = ()
    if sky_spectrum_path:
        peaks_b = sky_line_peak_indices_blue(nx_b, sky_spectrum_path)
        peaks_r = sky_line_peak_indices_red(nx_r, sky_spectrum_path)
    bg_fit_b, ext_b, params_b = _fit_bg_2d_and_aperture_flux(
        blue_img,
        trace_blue,
        center_px=center_blue,
        width_px=width_px,
        b_sample=b_proj,
        tp=tp_blue,
        nx=nx_b,
        legendre_bcd=legendre_blue,
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
    )
    bg_fit_r, ext_r, params_r = _fit_bg_2d_and_aperture_flux(
        red_img,
        trace_red,
        center_px=center_red,
        width_px=width_px,
        b_sample=b_proj,
        tp=tp_red,
        nx=nx_r,
        legendre_bcd=legendre_red,
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
    )
    out: dict = {
        "bg_full_mse_blue": float("nan"),
        "bg_full_mse_red": float("nan"),
        "bg_full_mse": float("nan"),
        "gal_ap_mse_blue": float("nan"),
        "gal_ap_mse_red": float("nan"),
        "gal_ap_mse": float("nan"),
        "gal_ap_shape_blue": float("nan"),
        "gal_ap_shape_red": float("nan"),
        "gal_ap_shape": float("nan"),
        "gal_ap_bias_blue": float("nan"),
        "gal_ap_bias_red": float("nan"),
        "gal_ap_bias": float("nan"),
        "gal_ap_shape_loss_blue": float("nan"),
        "gal_ap_shape_loss_red": float("nan"),
        "gal_ap_shape_loss": float("nan"),
        "gal_ap_block_residual": float("nan"),
        "gal_ap_block_residual_blue": float("nan"),
        "gal_ap_block_residual_red": float("nan"),
        "gal_ap_spurious_rms": float("nan"),
        "gal_ap_sn_leak": float("nan"),
        "gal_ap_gal_amp_max": float("nan"),
        "bg_hf_roughness": float("nan"),
        "bg_center_column_loss": float("nan"),
        "bg_center_column_loss_blue": float("nan"),
        "bg_center_column_loss_red": float("nan"),
        "bg_band_width_penalty": float("nan"),
        "band_lo_px": float("nan"),
        "band_hi_px": float("nan"),
        # Legacy keys used by population plots
        "bg_ap_mse": float("nan"),
        "bg_ap_mse_blue": float("nan"),
        "bg_ap_mse_red": float("nan"),
    }
    gal_mses: list[float] = []
    gal_shapes: list[float] = []
    gal_biases: list[float] = []
    gal_block_residuals: list[float] = []
    gal_shape_losses: list[float] = []
    spurious_scores: list[float] = []
    sn_leak_scores: list[float] = []
    gal_amp_max = 0.0
    full_mses: list[float] = []
    hf_scores: list[float] = []
    center_col_scores: list[float] = []
    band_pen, band_lo, band_hi = bg_band_width_penalty(
        b_proj,
        min_band_px=float(min_band_px),
    )
    out["bg_band_width_penalty"] = float(band_pen)
    out["band_lo_px"] = float(band_lo)
    out["band_hi_px"] = float(band_hi)
    try:
        truth_b, truth_r = load_truth_spectra(data_root, row)
    except (OSError, FileNotFoundError, ValueError):
        truth_b, truth_r = None, None
    for arm, ext, trace, tp, leg, peaks, sn_truth, bg_fit, sci, ap_params in (
        ("blue", ext_b, trace_blue, tp_blue, legendre_blue, peaks_b, truth_b, bg_fit_b, blue_img, params_b),
        ("red", ext_r, trace_red, tp_red, legendre_red, peaks_r, truth_r, bg_fit_r, red_img, params_r),
    ):
        arm_out = _arm_galaxy_metrics(
            ext_bg=ext,
            data_root=data_root,
            row=row,
            arm=arm,
            trace=trace,
            width_px=width_px,
            sn_truth=sn_truth,
            sky_line_peaks=peaks,
            ap_low_px=ap_low_px,
            ap_high_px=ap_high_px,
            robust_shape=robust_shape,
            huber_delta_sigma=huber_delta_sigma,
            bg_fit_2d=bg_fit,
            science_2d=sci,
            apall_params=ap_params,
            center_col_block_detrend=center_col_block_detrend,
            center_col_detrend_spatial=center_col_detrend_spatial,
            sky_spectrum_path=sky_spectrum_path,
        )
        for k, v in arm_out.items():
            out[k] = v
        gm = arm_out.get(f"gal_ap_mse_{arm}", float("nan"))
        gs = arm_out.get(f"gal_ap_shape_{arm}", float("nan"))
        gb = arm_out.get(f"gal_ap_bias_{arm}", float("nan"))
        br = arm_out.get(f"gal_ap_block_residual_{arm}", float("nan"))
        gl = arm_out.get(f"gal_ap_shape_loss_{arm}", float("nan"))
        sp = arm_out.get(f"gal_ap_spurious_{arm}", float("nan"))
        slk = arm_out.get(f"gal_ap_sn_leak_{arm}", float("nan"))
        ga = arm_out.get(f"gal_ap_gal_amp_{arm}", float("nan"))
        fm = arm_out.get(f"bg_full_mse_{arm}", float("nan"))
        if np.isfinite(gm):
            gal_mses.append(float(gm))
            out[f"gal_ap_mse_{arm}"] = float(gm)
            out[f"bg_ap_mse_{arm}"] = float(gm)
        if np.isfinite(gs):
            gal_shapes.append(float(gs))
            out[f"gal_ap_shape_{arm}"] = float(gs)
        if np.isfinite(gb):
            gal_biases.append(float(gb))
            out[f"gal_ap_bias_{arm}"] = float(gb)
        if np.isfinite(br):
            gal_block_residuals.append(float(br))
            out[f"gal_ap_block_residual_{arm}"] = float(br)
        if np.isfinite(gl):
            gal_shape_losses.append(float(gl))
            out[f"gal_ap_shape_loss_{arm}"] = float(gl)
        if np.isfinite(sp) and sp > 0.0:
            spurious_scores.append(float(sp))
            out[f"gal_ap_spurious_{arm}"] = float(sp)
        if np.isfinite(slk) and slk > 0.0:
            sn_leak_scores.append(float(slk))
            out[f"gal_ap_sn_leak_{arm}"] = float(slk)
        if np.isfinite(ga):
            gal_amp_max = max(gal_amp_max, float(ga))
            out[f"gal_ap_gal_amp_{arm}"] = float(ga)
        if np.isfinite(fm):
            full_mses.append(float(fm))
            out[f"bg_full_mse_{arm}"] = float(fm)
        hf = arm_out.get(f"bg_hf_roughness_{arm}", float("nan"))
        if np.isfinite(hf):
            hf_scores.append(float(hf))
            out[f"bg_hf_roughness_{arm}"] = float(hf)
        cc = arm_out.get(f"bg_center_column_loss_{arm}", float("nan"))
        if np.isfinite(cc):
            center_col_scores.append(float(cc))
            out[f"bg_center_column_loss_{arm}"] = float(cc)
        for k in (f"_bg_fit_2d_{arm}", f"_bg_truth_2d_{arm}", f"_center_col_detail_{arm}"):
            if k in arm_out:
                out[k] = arm_out[k]
    if gal_mses:
        out["gal_ap_mse"] = float(np.mean(gal_mses))
        out["bg_ap_mse"] = out["gal_ap_mse"]
    if gal_shapes:
        out["gal_ap_shape"] = float(np.mean(gal_shapes))
    if gal_biases:
        out["gal_ap_bias"] = float(np.mean(gal_biases))
    if gal_block_residuals:
        out["gal_ap_block_residual"] = float(np.mean(gal_block_residuals))
    if gal_shape_losses:
        out["gal_ap_shape_loss"] = float(np.mean(gal_shape_losses))
    if spurious_scores:
        out["gal_ap_spurious_rms"] = float(np.max(spurious_scores))
    else:
        out["gal_ap_spurious_rms"] = 0.0
    if sn_leak_scores:
        out["gal_ap_sn_leak"] = float(np.max(sn_leak_scores))
    else:
        out["gal_ap_sn_leak"] = 0.0
    if gal_amp_max > 0.0:
        out["gal_ap_gal_amp_max"] = float(gal_amp_max)
    if full_mses:
        out["bg_full_mse"] = float(np.mean(full_mses))
    if hf_scores:
        out["bg_hf_roughness"] = float(np.mean(hf_scores))
    if center_col_scores:
        out["bg_center_column_loss"] = float(np.mean(center_col_scores))
    try:
        _, gal_tr_b = simulator_trace_pair_from_row(row, "blue", nx_b)
        _, gal_tr_r = simulator_trace_pair_from_row(row, "red", nx_r)
        out["_gal_trace_blue"] = np.asarray(gal_tr_b, dtype=np.float64)
        out["_gal_trace_red"] = np.asarray(gal_tr_r, dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        pass
    out["_bg_extracted_blue"] = ext_b
    out["_bg_extracted_red"] = ext_r
    out["_bg_fit_2d_blue"] = bg_fit_b
    out["_bg_fit_2d_red"] = bg_fit_r
    return out
