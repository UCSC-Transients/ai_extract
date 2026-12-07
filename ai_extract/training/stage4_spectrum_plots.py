"""Stage 4 spectrum diagnostics: multi-panel holdout figures + population plots."""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ai_extract.models.stage3_spectrum_loss import (
    _gaussian_smooth_1d,
    _normalize_robust,
    spectrum_loss,
)
from ai_extract.training.galaxy_aperture_shape_loss import (
    DEFAULT_BIN_SIZE,
    _bin_1d,
    _normalize_robust as _normalize_robust_gal,
)
from ai_extract.training.stage4_bg_center_column_loss import (
    DEFAULT_HALF_WIDTH_PX,
    eval_background_line,
    pick_spread_column_indices,
    pick_worst_column_indices,
    trace_window_ratio_integral,
)
from ai_extract.training.synthetic_bg_truth import ForwardBgTruth1d, analytic_bg_truth_at_offset
from ai_extract.utils.simple_apall import (
    apall_background_sample_points,
    fit_background,
    fit_background_line_coeffs,
)
from ai_extract.training.stage4_extraction import (
    STAGE4_BG_GROW,
    STAGE4_BG_HIGH_REJECT,
    STAGE4_BG_LOW_REJECT,
    STAGE4_BG_NAVERAGE,
    STAGE4_BG_NITERATE,
    STAGE4_BG_ORDER,
)
from ai_extract.training.stage4_spectrum_loss import STAGE4_LOSS_KWARGS


def obs_tag_from_row(row, base_idx: int) -> str:
    m = re.search(r"obs(\d+)", str(row.get("blue_image", "")))
    return f"obs{int(m.group(1)):04d}" if m else f"idx{base_idx:04d}"


def _neg_penalty_mask(pred: np.ndarray, err: np.ndarray | None, lkw: dict) -> np.ndarray:
    """Pixel mask expanded from binned neg-penalty regions (for shaded row-3 bands)."""
    from ai_extract.models.stage3_spectrum_loss import _bin_1d

    pt = torch.tensor(pred, dtype=torch.float64)
    sm = _gaussian_smooth_1d(pt, sigma=lkw["smooth_sigma"]).numpy()
    spb = _bin_1d(torch.tensor(sm), lkw["neg_bin_size"]).numpy()
    if err is not None and err.size == pred.size:
        se = _gaussian_smooth_1d(torch.tensor(err, dtype=torch.float64), sigma=lkw["smooth_sigma"]).numpy()
        seb = _bin_1d(torch.tensor(se), lkw["neg_bin_size"]).clamp(min=1e-6).numpy()
        penalized = np.maximum((-spb / seb) - lkw["neg_snr_clip"], 0.0) > 0
    else:
        penalized = spb < 0
    bs = lkw["neg_bin_size"]
    mask = np.zeros(pred.size, dtype=bool)
    for i, p in enumerate(penalized):
        mask[i * bs : (i + 1) * bs] = bool(p)
    return mask


def plot_spectrum_6panel(
    *,
    tag: str,
    blue_img: np.ndarray,
    red_img: np.ndarray,
    y_spine_b: np.ndarray,
    y_spine_r: np.ndarray,
    center_blue: float,
    center_red: float,
    width_px: float,
    b_sample: list[float],
    b_spec: np.ndarray,
    r_spec: np.ndarray,
    b_truth: np.ndarray,
    r_truth: np.ndarray,
    b_err: np.ndarray | None,
    r_err: np.ndarray | None,
    loss_parts: dict,
    out_path: str,
) -> None:
    nx = b_spec.size
    x = np.arange(nx)
    half_w = 0.5 * width_px
    b_sample = [float(v) for v in b_sample]
    lkw = STAGE4_LOSS_KWARGS

    fig, axs = plt.subplots(3, 2, figsize=(14, 10))

    for ax, img, y_sp, center_px, arm in [
        (axs[0, 0], blue_img, y_spine_b, center_blue, "blue"),
        (axs[0, 1], red_img, y_spine_r, center_red, "red"),
    ]:
        v1, v2 = np.percentile(img[np.isfinite(img)], [5, 99])
        ax.imshow(img, origin="lower", aspect="auto", cmap="gray", vmin=v1, vmax=v2)
        ax.plot(x, y_sp, color="cyan", lw=1.2, label="trace")
        ax.plot(x, y_sp - half_w, color="blue", lw=1.0, ls="-", label="aperture")
        ax.plot(x, y_sp + half_w, color="blue", lw=1.0, ls="-")
        for off in b_sample:
            ax.plot(x, y_sp + off, color="red", lw=0.9, ls="--", alpha=0.85)
        ax.axhline(center_px, color="yellow", ls=":", lw=0.9, alpha=0.7)
        ax.set_title(
            f"{arm}: raw FITS + aperture/background (w={width_px:.1f}, c={center_px:.1f})"
        )
        ax.legend(loc="upper right", fontsize=6)

    for ax, pred, truth, arm in [
        (axs[1, 0], b_spec, b_truth, "blue"),
        (axs[1, 1], r_spec, r_truth, "red"),
    ]:
        ax.plot(x, pred, color="steelblue", lw=1.0, label="extracted")
        ax.plot(x, truth, color="black", lw=1.0, alpha=0.75, label="truth")
        ax.set_title(f"{arm}: extracted vs truth")
        ax.legend(fontsize=7)
        ax.set_xlabel("pixel")

    for ax, pred, truth, err, arm in [
        (axs[2, 0], b_spec, b_truth, b_err, "blue"),
        (axs[2, 1], r_spec, r_truth, r_err, "red"),
    ]:
        parts = spectrum_loss(
            torch.tensor(pred, dtype=torch.float32),
            torch.tensor(truth, dtype=torch.float32),
            torch.tensor(err, dtype=torch.float32) if err is not None else None,
            **lkw,
        )
        pn = _normalize_robust(torch.tensor(pred, dtype=torch.float64)).numpy()
        tn = _normalize_robust(torch.tensor(truth, dtype=torch.float64)).numpy()
        sm = _gaussian_smooth_1d(torch.tensor(pred, dtype=torch.float64), sigma=lkw["smooth_sigma"]).numpy()
        mask = _neg_penalty_mask(pred, err, lkw)
        ax.plot(x, pn, color="steelblue", lw=1.0, label="pred norm")
        ax.plot(x, tn, color="black", lw=1.0, alpha=0.7, label="truth norm")
        ax.plot(x, sm, color="orange", lw=1.1, ls="--", label="smooth pred")
        if np.any(mask):
            y0 = np.minimum(pn, tn).min() - 0.5
            y1 = np.maximum(pn, tn).max() + 0.5
            ax.fill_between(x, y0, y1, where=mask, color="red", alpha=0.25, label="neg penalty")
        ax.set_title(
            f"{arm}: norm + neg shade  neg={parts['neg']:.3f} "
            f"neg_res={parts.get('neg_resid', torch.tensor(0.0)).item():.3f}"
        )
        ax.legend(fontsize=6)

    fig.suptitle(
        f"{tag}  spec={loss_parts.get('total', 0):.4f}  shape={loss_parts.get('shape', 0):.4f}  "
        f"neg={loss_parts.get('neg', 0):.4f}  b={b_sample}",
        fontsize=9,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _expand_binned(binned: np.ndarray, bin_size: int, n: int) -> np.ndarray:
    if binned.size == 0:
        return np.zeros(n, dtype=np.float64)
    out = np.repeat(binned, max(1, int(bin_size)))
    if out.size >= n:
        return out[:n]
    pad = np.full(n - out.size, out[-1], dtype=np.float64)
    return np.concatenate([out, pad])


def plot_bg_6panel(
    *,
    tag: str,
    blue_ext_bg: np.ndarray,
    blue_bg_truth: np.ndarray,
    blue_ext_gal: np.ndarray,
    blue_gal_truth: np.ndarray,
    blue_gal_residual: np.ndarray,
    red_ext_bg: np.ndarray,
    red_bg_truth: np.ndarray,
    red_ext_gal: np.ndarray,
    red_gal_truth: np.ndarray,
    red_gal_residual: np.ndarray,
    out_path: str,
    width_px: float = 1.0,
    gal_ap_shape_loss: float | None = None,
    gal_ap_shape_loss_blue: float | None = None,
    gal_ap_shape_loss_red: float | None = None,
    gal_ap_block_residual: float | None = None,
    gal_ap_block_residual_blue: float | None = None,
    gal_ap_block_residual_red: float | None = None,
    gal_ap_sn_leak: float | None = None,
    gal_ap_bias: float | None = None,
    gal_ap_mse: float | None = None,
    gal_ap_mse_blue: float | None = None,
    gal_ap_mse_red: float | None = None,
) -> None:
    """3×2: full bg | sky-sub galaxy | galaxy residual (blue left, red right)."""
    fig, axs = plt.subplots(3, 2, figsize=(14, 9), sharex="col")
    rows = (
        ("fitted bg vs gal+sky", "ext_bg", "bg_truth", None),
        ("sky-sub bg vs galaxy", "ext_gal", "gal_truth", None),
        ("galaxy residual (train block+SN)", "gal_res", "zero", "gal_ap_block"),
    )
    for col, (ext_bg, bg_t, ext_gal, gal_t, gal_res) in enumerate(
        (
            (blue_ext_bg, blue_bg_truth, blue_ext_gal, blue_gal_truth, blue_gal_residual),
            (red_ext_bg, red_bg_truth, red_ext_gal, red_gal_truth, red_gal_residual),
        )
    ):
        arm = "blue" if col == 0 else "red"
        loss_arm = gal_ap_shape_loss_blue if col == 0 else gal_ap_shape_loss_red
        block_arm = gal_ap_block_residual_blue if col == 0 else gal_ap_block_residual_red
        mse_arm = gal_ap_mse_blue if col == 0 else gal_ap_mse_red
        for row_i, (title, _, _, metric_key) in enumerate(rows):
            ax = axs[row_i, col]
            if row_i == 0:
                n = min(ext_bg.size, bg_t.size)
                x = np.arange(n)
                ax.plot(x, bg_t[:n], color="black", lw=1.0, label="truth (gal+sky)")
                ax.plot(x, ext_bg[:n], color="steelblue", lw=1.0, ls="--", label="fitted bg")
            elif row_i == 1:
                n = min(ext_gal.size, gal_t.size)
                x = np.arange(n)
                ax.plot(x, gal_t[:n], color="black", lw=1.0, label="galaxy truth")
                ax.plot(x, ext_gal[:n], color="steelblue", lw=1.0, ls="--", label="sky-sub fitted bg")
                e_b = _bin_1d(_normalize_robust_gal(ext_gal[:n]), DEFAULT_BIN_SIZE)
                t_b = _bin_1d(_normalize_robust_gal(gal_t[:n]), DEFAULT_BIN_SIZE)
                ax.plot(
                    x,
                    _expand_binned(t_b, DEFAULT_BIN_SIZE, n),
                    color="black",
                    lw=0.8,
                    alpha=0.35,
                    ls=":",
                    label="binned norm truth",
                )
                ax.plot(
                    x,
                    _expand_binned(e_b, DEFAULT_BIN_SIZE, n),
                    color="steelblue",
                    lw=0.8,
                    alpha=0.35,
                    ls=":",
                    label="binned norm pred",
                )
            else:
                n = gal_res.size
                x = np.arange(n)
                ax.plot(x, gal_res[:n], color="crimson", lw=1.0, label="residual")
                ax.axhline(0.0, color="gray", lw=0.6)
            if metric_key == "gal_ap_block":
                block_s = (
                    f"{block_arm:.4g}"
                    if block_arm is not None and np.isfinite(block_arm)
                    else "n/a"
                )
                loss_s = (
                    f"{loss_arm:.4g}"
                    if loss_arm is not None and np.isfinite(loss_arm)
                    else "n/a"
                )
                bias_s = (
                    f"{gal_ap_bias:.2g}"
                    if gal_ap_bias is not None and np.isfinite(gal_ap_bias)
                    else "n/a"
                )
                mse_s = f"{mse_arm:.4g}" if mse_arm is not None and np.isfinite(mse_arm) else "n/a"
                ax.set_title(
                    f"{arm}: {title}  L={loss_s}  block={block_s}  bias={bias_s}  MSE={mse_s}"
                )
            else:
                ax.set_title(f"{arm}: {title}")
            ax.set_xlabel("dispersion pixel")
            ax.set_ylabel("flux")
            if row_i < 2:
                ax.legend(fontsize=7)
    loss_all = (
        f"{gal_ap_shape_loss:.4g}"
        if gal_ap_shape_loss is not None and np.isfinite(gal_ap_shape_loss)
        else "n/a"
    )
    block_all = (
        f"{gal_ap_block_residual:.4g}"
        if gal_ap_block_residual is not None and np.isfinite(gal_ap_block_residual)
        else "n/a"
    )
    sn_s = (
        f"{gal_ap_sn_leak:.4g}"
        if gal_ap_sn_leak is not None and np.isfinite(gal_ap_sn_leak)
        else "n/a"
    )
    bias_s = (
        f"{gal_ap_bias:.2g}" if gal_ap_bias is not None and np.isfinite(gal_ap_bias) else "n/a"
    )
    mse_all = f"{gal_ap_mse:.4g}" if gal_ap_mse is not None and np.isfinite(gal_ap_mse) else "n/a"
    fig.suptitle(
        f"{tag}  L_gal={loss_all}  L_block={block_all}  L_sn={sn_s}  "
        f"bias={bias_s}  MSE={mse_all} (diag)  w={width_px:.1f}px",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _region_y_bounds(trace_y: float, offset_lo: float, offset_hi: float, ny: int) -> tuple[float, float]:
    lo = float(trace_y + min(offset_lo, offset_hi))
    hi = float(trace_y + max(offset_lo, offset_hi))
    return max(-0.5, lo), min(float(ny) - 0.5, hi)


def _shade_row_band(ax, x0: float, x1: float, *, color: str, alpha: float, label: str | None) -> None:
    lo, hi = sorted((x0, x1))
    ax.axvspan(lo, hi, color=color, alpha=alpha, label=label)


def _pixel_overlap_weights(ny: int, lo: float, hi: float) -> np.ndarray:
    lo_i, hi_i = sorted((float(lo), float(hi)))
    lo_c = max(lo_i, -0.5)
    hi_c = min(hi_i, float(ny) - 0.5)
    if hi_c <= lo_c:
        return np.zeros(int(ny), dtype=np.float64)
    rows = np.arange(int(ny), dtype=np.float64)
    pix_lo = rows - 0.5
    pix_hi = rows + 0.5
    return np.maximum(0.0, np.minimum(pix_hi, hi_c) - np.maximum(pix_lo, lo_c))


def _linear_bg_bridge(
    y: np.ndarray,
    *,
    y_lo: float,
    y_hi: float,
    v_lo: float,
    v_hi: float,
) -> np.ndarray:
    if abs(y_hi - y_lo) < 1e-6:
        return np.full_like(y, v_lo, dtype=np.float64)
    slope = (v_hi - v_lo) / (y_hi - y_lo)
    return v_lo + slope * (y - y_lo)


def _plot_arm_spatial_profile(
    ax,
    *,
    arm: str,
    image: np.ndarray,
    trace_y: np.ndarray,
    width_px: float,
    b_sample: list[float],
    tp,
    legendre_bcd: tuple[float, float, float] | None,
    x_col: int,
    bg_truth_2d: np.ndarray | None = None,
    gal_ap_1d: np.ndarray | None = None,
    x_pad_px: float = 8.0,
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
) -> None:
    from ai_extract.training.stage4_extraction import trace_params_to_apall_dict
    from ai_extract.utils.simple_apall import apall_background_sample_points, fit_background

    ny, nx = image.shape
    x_col = int(np.clip(x_col, 0, nx - 1))
    b_sample = [float(v) for v in b_sample]
    params = trace_params_to_apall_dict(
        tp,
        center_px=float(trace_y[x_col]),
        width_px=float(width_px),
        b_sample=b_sample,
        nx=nx,
        legendre_bcd=legendre_bcd,
    )
    bg_fit = fit_background(np.asarray(image, dtype=np.float64), trace_y, params)

    y = np.arange(ny, dtype=np.float64)
    trace_x = float(trace_y[x_col])
    if ap_low_px is not None and ap_high_px is not None:
        ap0, ap1 = trace_x - float(ap_low_px), trace_x + float(ap_high_px)
    else:
        half_w = 0.5 * float(width_px)
        ap0, ap1 = trace_x - half_w, trace_x + half_w
    b0, b1, b2, b3 = b_sample

    lo0, lo1 = _region_y_bounds(trace_x, b0, b1, ny)
    hi0, hi1 = _region_y_bounds(trace_x, b2, b3, ny)

    prof = image[:, x_col]
    fit_col = bg_fit[:, x_col]

    w_ap = _pixel_overlap_weights(ny, ap0, ap1)
    ap_rows = np.flatnonzero(w_ap > 0.0)
    x_fit_rel, y_fit = apall_background_sample_points(prof, trace_x, params)

    x_view_lo = max(0.0, min(lo0, ap0) - x_pad_px)
    x_view_hi = min(float(ny - 1), max(hi1, ap1) + x_pad_px)
    x_view_mask = (y >= x_view_lo) & (y <= x_view_hi)

    _shade_row_band(ax, lo0, lo1, color="steelblue", alpha=0.18, label="bg bands")
    _shade_row_band(ax, hi0, hi1, color="steelblue", alpha=0.18, label=None)
    _shade_row_band(ax, ap0, ap1, color="gold", alpha=0.28, label="SN aperture")

    # Use step plots so bin support is explicit (pixel i spans [i-0.5, i+0.5]).
    ax.step(y, prof, where="mid", color="black", lw=1.1, label="data", zorder=3)
    ax.step(y, fit_col, where="mid", color="crimson", lw=1.4, ls="--", label="apall bg fit", zorder=2)

    if x_fit_rel.size >= 2:
        rows_fit = trace_x + x_fit_rel
        ax.scatter(
            rows_fit,
            y_fit,
            s=72,
            c="steelblue",
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=f"ICFIT pts (n={x_fit_rel.size})",
        )
        linear = _linear_bg_bridge(
            y,
            y_lo=float(rows_fit[0]),
            y_hi=float(rows_fit[-1]),
            v_lo=float(y_fit[0]),
            v_hi=float(y_fit[-1]),
        )
        ax.plot(y, linear, color="darkorange", lw=1.0, ls=":", label="2-pt bridge", zorder=2)

    gal_note = ""
    if bg_truth_2d is not None and bg_truth_2d.shape == image.shape:
        truth_col = bg_truth_2d[:, x_col]
        if x_fit_rel.size >= 2:
            rows_fit = trace_x + x_fit_rel
            sky_est = float(np.median(truth_col[np.round(rows_fit).astype(int)]))
        else:
            sky_est = float(np.median(truth_col))
        gal_spatial = truth_col - sky_est
        ax.step(y, truth_col, where="mid", color="forestgreen", lw=1.0, alpha=0.75, label="truth gal+sky", zorder=2)
        ax.step(
            y,
            gal_spatial,
            where="mid",
            color="limegreen",
            lw=1.2,
            alpha=0.9,
            label="truth galaxy (approx)",
            zorder=2,
        )
    if gal_ap_1d is not None and x_col < gal_ap_1d.size:
        gal_note = f"  gal_ap[x]={float(gal_ap_1d[x_col]):.1f}"

    ax.axvline(trace_x, color="cyan", lw=0.8, ls="-", alpha=0.8, zorder=1)
    ax.axvline(ap0, color="goldenrod", lw=0.9, ls="--", alpha=0.85, zorder=1)
    ax.axvline(ap1, color="goldenrod", lw=0.9, ls="--", alpha=0.85, zorder=1)

    data_vals: list[np.ndarray] = [prof[x_view_mask]]
    if x_fit_rel.size:
        rows_fit = trace_x + x_fit_rel
        data_vals.append(prof[np.clip(np.round(rows_fit).astype(int), 0, ny - 1)])
    if ap_rows.size:
        data_vals.append(prof[ap_rows])
    stacked = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in data_vals if v.size])
    stacked = stacked[np.isfinite(stacked)]
    if stacked.size:
        y_lo = float(np.min(stacked))
        y_hi = float(np.max(stacked))
        y_margin = max(0.05 * (y_hi - y_lo), 1.0)
        ax.set_ylim(y_lo - y_margin, y_hi + y_margin)
    ax.set_xlim(x_view_lo, x_view_hi)
    ax.set_autoscale_on(False)

    ax.set_xlabel("spatial row (y)")
    ax.set_ylabel("counts")
    if ap_low_px is not None and ap_high_px is not None:
        w_note = f"  ap_low={float(ap_low_px):.2g} ap_high={float(ap_high_px):.2g}px"
    else:
        w_note = f"  w={width_px:.2g}px"
    bg_note = f"  icfit_pts={int(x_fit_rel.size)}"
    ax.set_title(f"{arm} @ x={x_col}{gal_note}{w_note}{bg_note}")
    handles, labels = ax.get_legend_handles_labels()
    dedup: dict[str, object] = {}
    for h, lab in zip(handles, labels):
        if lab.startswith("_") or lab in dedup:
            continue
        dedup[lab] = h
    ax.legend(dedup.values(), dedup.keys(), fontsize=7, loc="upper right")


def plot_bg_spatial_profile(
    *,
    tag: str,
    blue_img: np.ndarray,
    red_img: np.ndarray,
    trace_blue: np.ndarray,
    trace_red: np.ndarray,
    tp_blue,
    tp_red,
    b_sample: list[float],
    width_px: float,
    out_path: str,
    legendre_blue: tuple[float, float, float] | None = None,
    legendre_red: tuple[float, float, float] | None = None,
    blue_bg_truth_2d: np.ndarray | None = None,
    red_bg_truth_2d: np.ndarray | None = None,
    blue_gal_ap: np.ndarray | None = None,
    red_gal_ap: np.ndarray | None = None,
    x_cols: tuple[int, int] | None = None,
    gal_ap_block: float | None = None,
    bg_center_col_loss: float | None = None,
    ap_low_px: float | None = None,
    ap_high_px: float | None = None,
) -> None:
    """
    Spatial cut at dispersion column(s): data, bg bands, aperture, linear bg fit,
    and reference line between band medians across the aperture.
    """
    nx_b = blue_img.shape[1]
    nx_r = red_img.shape[1]
    if x_cols is None:
        x_cols = (nx_b // 2, nx_r // 2)
    x_b, x_r = int(x_cols[0]), int(x_cols[1])

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    _plot_arm_spatial_profile(
        axs[0],
        arm="blue",
        image=blue_img,
        trace_y=trace_blue,
        width_px=width_px,
        b_sample=b_sample,
        tp=tp_blue,
        legendre_bcd=legendre_blue,
        x_col=x_b,
        bg_truth_2d=blue_bg_truth_2d,
        gal_ap_1d=blue_gal_ap,
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
    )
    _plot_arm_spatial_profile(
        axs[1],
        arm="red",
        image=red_img,
        trace_y=trace_red,
        width_px=width_px,
        b_sample=b_sample,
        tp=tp_red,
        legendre_bcd=legendre_red,
        x_col=x_r,
        bg_truth_2d=red_bg_truth_2d,
        gal_ap_1d=red_gal_ap,
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
    )
    block_s = (
        f"{gal_ap_block:.4g}"
        if gal_ap_block is not None and np.isfinite(gal_ap_block)
        else "n/a"
    )
    center_s = (
        f"{bg_center_col_loss:.4g}"
        if bg_center_col_loss is not None and np.isfinite(bg_center_col_loss)
        else "n/a"
    )
    b_s = ", ".join(f"{v:.1f}" for v in b_sample)
    if ap_low_px is not None and ap_high_px is not None:
        ap_s = f"ap_low={float(ap_low_px):.1f} ap_high={float(ap_high_px):.1f}px"
    else:
        ap_s = f"w={width_px:.1f}px"
    fig.suptitle(
        f"{tag}  spatial bg profile  L_block={block_s}  L_center_col={center_s}  {ap_s}  b=[{b_s}]",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _center_col_score_lookup(detail) -> dict[int, object]:
    if detail is None:
        return {}
    return {int(c.x): c for c in detail.columns}


def _center_col_apall_params(width_px: float, b_sample: list[float]) -> dict:
    return {
        "width": float(width_px),
        "b_sample": [float(v) for v in b_sample],
        "b_order": int(STAGE4_BG_ORDER),
        "b_naverage": int(STAGE4_BG_NAVERAGE),
        "b_niterate": int(STAGE4_BG_NITERATE),
        "b_low_reject": float(STAGE4_BG_LOW_REJECT),
        "b_high_reject": float(STAGE4_BG_HIGH_REJECT),
        "b_grow": float(STAGE4_BG_GROW),
    }


def _plot_center_col_panel(
    ax,
    *,
    arm: str,
    image: np.ndarray,
    bg_truth: np.ndarray,
    trace_y: np.ndarray,
    width_px: float,
    b_sample: list[float],
    apall_params: dict,
    forward: ForwardBgTruth1d | None,
    x_col: int,
    bg_fit_2d: np.ndarray | None = None,
    col_score=None,
    half_width_px: float = DEFAULT_HALF_WIDTH_PX,
    x_pad_px: float = 8.0,
) -> None:
    ny, nx = image.shape
    x_col = int(np.clip(x_col, 0, nx - 1))
    b_sample = [float(v) for v in b_sample]
    y = np.arange(ny, dtype=np.float64)
    trace_x = float(trace_y[x_col])
    y_offset = y - trace_x
    half_w = 0.5 * float(width_px)
    ap0, ap1 = -half_w, half_w
    b0, b1, b2, b3 = b_sample
    lo0, lo1 = _region_y_bounds(trace_x, b0, b1, ny)
    hi0, hi1 = _region_y_bounds(trace_x, b2, b3, ny)
    lo0_o, lo1_o = lo0 - trace_x, lo1 - trace_x
    hi0_o, hi1_o = hi0 - trace_x, hi1 - trace_x

    prof = image[:, x_col]
    if bg_fit_2d is not None and bg_fit_2d.shape == image.shape:
        fit_col = np.asarray(bg_fit_2d[:, x_col], dtype=np.float64)
    else:
        fit_col = fit_background(np.asarray(image, dtype=np.float64), trace_y, apall_params)[:, x_col]

    x_fit_rel, y_fit = apall_background_sample_points(prof, trace_x, apall_params)
    w_ap = _pixel_overlap_weights(ny, trace_x + ap0, trace_x + ap1)
    ap_rows = np.flatnonzero(w_ap > 0.0)

    win_lo = -float(half_width_px)
    win_hi = float(half_width_px)
    x_view_lo = max(win_lo - x_pad_px, min(lo0_o, ap0, win_lo) - x_pad_px)
    x_view_hi = min(win_hi + x_pad_px, max(hi1_o, ap1, win_hi) + x_pad_px)
    view_mask = (y_offset >= x_view_lo) & (y_offset <= x_view_hi)

    _shade_row_band(ax, lo0_o, lo1_o, color="steelblue", alpha=0.18, label="bg bands")
    _shade_row_band(ax, hi0_o, hi1_o, color="steelblue", alpha=0.18, label=None)
    _shade_row_band(ax, ap0, ap1, color="gold", alpha=0.28, label="SN aperture")
    ax.axvspan(win_lo, win_hi, color="mediumpurple", alpha=0.15, label="metric window")

    ax.step(
        y_offset,
        prof,
        where="mid",
        color="black",
        lw=1.1,
        label="data",
        zorder=3,
    )
    ax.step(
        y_offset,
        fit_col,
        where="mid",
        color="crimson",
        lw=1.4,
        ls="--",
        label="apall bg fit",
        zorder=2,
    )

    if x_fit_rel.size >= 2:
        ax.scatter(
            x_fit_rel,
            y_fit,
            s=72,
            c="steelblue",
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=f"ICFIT pts (n={x_fit_rel.size})",
        )
        bridge = _linear_bg_bridge(
            y_offset,
            y_lo=float(x_fit_rel[0]),
            y_hi=float(x_fit_rel[-1]),
            v_lo=float(y_fit[0]),
            v_hi=float(y_fit[-1]),
        )
        ax.plot(y_offset, bridge, color="darkorange", lw=1.0, ls=":", label="2-pt bridge", zorder=2)

    line = fit_background_line_coeffs(prof, trace_x, apall_params)
    y_dense = np.linspace(win_lo, win_hi, 128)
    b_dense = g_dense = ratio_err = None
    if line is not None and forward is not None:
        intercept, slope = line
        b_dense = eval_background_line(intercept, slope, y_dense)
        g_dense = analytic_bg_truth_at_offset(
            y_dense,
            forward=forward,
            x_col=x_col,
            sn_trace_y=trace_x,
            ny=ny,
            nx=nx,
        )
        ax.plot(y_dense, b_dense, color="firebrick", lw=1.0, ls="-.", label="metric b(y')", zorder=2)
        ax.plot(y_dense, g_dense, color="forestgreen", lw=1.0, alpha=0.85, label="metric g(y')", zorder=2)
        floor = 1.0
        b_safe = np.where(np.abs(b_dense) >= floor, b_dense, np.sign(b_dense) * floor)
        b_safe = np.where(b_safe == 0.0, floor, b_safe)
        ratio_err = np.abs(g_dense / b_safe - 1.0)
        ax.plot(y_dense, ratio_err, color="purple", lw=1.0, alpha=0.85, label="|g/b-1|")

    if forward is not None:
        g_col = analytic_bg_truth_at_offset(
            y_offset,
            forward=forward,
            x_col=x_col,
            sn_trace_y=trace_x,
            ny=ny,
            nx=nx,
        )
        ax.step(
            y_offset,
            g_col,
            where="mid",
            color="forestgreen",
            lw=1.0,
            alpha=0.45,
            label="truth g(y')",
            zorder=1,
        )

    ax.axvline(0.0, color="cyan", lw=0.8, ls="-", alpha=0.8, zorder=1)
    ax.axvline(ap0, color="goldenrod", lw=0.9, ls="--", alpha=0.85, zorder=1)
    ax.axvline(ap1, color="goldenrod", lw=0.9, ls="--", alpha=0.85, zorder=1)

    data_vals: list[np.ndarray] = [prof[view_mask], fit_col[view_mask]]
    if x_fit_rel.size:
        rows_fit = np.clip(np.round(trace_x + x_fit_rel).astype(int), 0, ny - 1)
        data_vals.append(prof[rows_fit])
        data_vals.append(y_fit)
    if ap_rows.size:
        data_vals.append(prof[ap_rows])
    if b_dense is not None and g_dense is not None:
        data_vals.extend([b_dense, g_dense])
    stacked = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in data_vals if np.size(v)])
    stacked = stacked[np.isfinite(stacked)]
    if stacked.size:
        y_lo = float(np.min(stacked))
        y_hi = float(np.max(stacked))
        y_margin = max(0.05 * (y_hi - y_lo), 1.0)
        ax.set_ylim(y_lo - y_margin, y_hi + y_margin)
    ax.set_xlim(x_view_lo, x_view_hi)

    integral = (
        float(col_score.norm_score)
        if col_score is not None and np.isfinite(col_score.norm_score)
        else float("nan")
    )
    if not np.isfinite(integral) and line is not None and forward is not None:
        intercept, slope = line
        integral = trace_window_ratio_integral(
            intercept,
            slope,
            forward=forward,
            x_col=x_col,
            sn_trace_y=trace_x,
            ny=ny,
            nx=nx,
            half_width_px=half_width_px,
        )
    in_mask = bool(col_score.in_mask) if col_score is not None else False
    mask_s = "mask" if in_mask else "skip"
    ax.set_title(
        f"{arm} x={x_col}  y'=0 @ trace  "
        f"int|g/b-1|={integral:.4g}  {mask_s}",
        fontsize=8,
    )
    ax.set_xlabel("y' = row - trace (px)")
    ax.set_ylabel("counts")
    handles, labels = ax.get_legend_handles_labels()
    dedup: dict[str, object] = {}
    for h, lab in zip(handles, labels):
        if lab.startswith("_") or lab in dedup:
            continue
        dedup[lab] = h
    ax.legend(dedup.values(), dedup.keys(), fontsize=5, loc="upper right")


def plot_bg_center_column_diagnostic(
    *,
    tag: str,
    blue_img: np.ndarray,
    red_img: np.ndarray,
    trace_blue: np.ndarray,
    trace_red: np.ndarray,
    tp_blue,
    tp_red,
    b_sample: list[float],
    width_px: float,
    out_path: str,
    legendre_blue: tuple[float, float, float] | None = None,
    legendre_red: tuple[float, float, float] | None = None,
    blue_fit: np.ndarray | None = None,
    red_fit: np.ndarray | None = None,
    blue_truth: np.ndarray | None = None,
    red_truth: np.ndarray | None = None,
    blue_detail=None,
    red_detail=None,
    pair_loss: float | None = None,
    blue_arm_loss: float | None = None,
    red_arm_loss: float | None = None,
    weight: float = 1.0,
    band_lo_px: float | None = None,
    band_hi_px: float | None = None,
    epoch: int | None = None,
    worst_columns: bool = False,
    n_cols: int = 5,
    gal_trace_blue: np.ndarray | None = None,
    gal_trace_red: np.ndarray | None = None,
    forward_blue: ForwardBgTruth1d | None = None,
    forward_red: ForwardBgTruth1d | None = None,
) -> None:
    """2×5 grid of spatial cuts at dispersion columns used by center-column loss."""
    if blue_fit is None or red_fit is None or blue_truth is None or red_truth is None:
        return

    apall_params = _center_col_apall_params(width_px, b_sample)

    nx_b, nx_r = blue_img.shape[1], red_img.shape[1]
    if worst_columns and blue_detail is not None:
        cols_b = pick_worst_column_indices(blue_detail, n_pick=n_cols)
    else:
        cols_b = pick_spread_column_indices(nx_b, n_pick=n_cols)
    if worst_columns and red_detail is not None:
        cols_r = pick_worst_column_indices(red_detail, n_pick=n_cols)
    else:
        cols_r = pick_spread_column_indices(nx_r, n_pick=n_cols)
    while len(cols_b) < n_cols:
        cols_b.append(cols_b[-1] if cols_b else nx_b // 2)
    while len(cols_r) < n_cols:
        cols_r.append(cols_r[-1] if cols_r else nx_r // 2)
    cols_b = cols_b[:n_cols]
    cols_r = cols_r[:n_cols]

    lookup_b = _center_col_score_lookup(blue_detail)
    lookup_r = _center_col_score_lookup(red_detail)

    fig, axs = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7), squeeze=False)
    for j, x_col in enumerate(cols_b):
        _plot_center_col_panel(
            axs[0, j],
            arm="blue",
            image=blue_img,
            bg_truth=np.asarray(blue_truth, dtype=np.float64),
            trace_y=trace_blue,
            width_px=width_px,
            b_sample=b_sample,
            apall_params=apall_params,
            forward=forward_blue,
            x_col=x_col,
            bg_fit_2d=np.asarray(blue_fit, dtype=np.float64),
            col_score=lookup_b.get(int(x_col)),
        )
    for j, x_col in enumerate(cols_r):
        _plot_center_col_panel(
            axs[1, j],
            arm="red",
            image=red_img,
            bg_truth=np.asarray(red_truth, dtype=np.float64),
            trace_y=trace_red,
            width_px=width_px,
            b_sample=b_sample,
            apall_params=apall_params,
            forward=forward_red,
            x_col=x_col,
            bg_fit_2d=np.asarray(red_fit, dtype=np.float64),
            col_score=lookup_r.get(int(x_col)),
        )

    pair_s = f"{pair_loss:.4g}" if pair_loss is not None and np.isfinite(pair_loss) else "n/a"
    blue_s = f"{blue_arm_loss:.4g}" if blue_arm_loss is not None and np.isfinite(blue_arm_loss) else "n/a"
    red_s = f"{red_arm_loss:.4g}" if red_arm_loss is not None and np.isfinite(red_arm_loss) else "n/a"
    wterm = (
        float(weight) * float(pair_loss)
        if pair_loss is not None and np.isfinite(pair_loss) and np.isfinite(weight)
        else float("nan")
    )
    wterm_s = f"{wterm:.4g}" if np.isfinite(wterm) else "n/a"
    b_s = ", ".join(f"{v:.1f}" for v in b_sample)
    band_s = ""
    if band_lo_px is not None and band_hi_px is not None and np.isfinite(band_lo_px):
        band_s = f"  band_lo={float(band_lo_px):.2g} band_hi={float(band_hi_px):.2g}px"
    epoch_s = f"  epoch {epoch}" if epoch is not None else ""
    fig.suptitle(
        f"{tag}{epoch_s}  L_center_col={pair_s} (blue={blue_s} red={red_s})  "
        f"w×L={wterm_s}  b=[{b_s}]{band_s}",
        fontsize=10,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_bg_1d_compare(
    *,
    tag: str,
    blue_extracted: np.ndarray,
    blue_truth: np.ndarray,
    red_extracted: np.ndarray,
    red_truth: np.ndarray,
    out_path: str,
    width_px: float = 1.0,
    bg_ap_mse: float | None = None,
    bg_ap_mse_blue: float | None = None,
    bg_ap_mse_red: float | None = None,
) -> None:
    """1D background in 1px SN aperture: fitted vs synthetic galaxy+sky (bg truth)."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=False)
    for ax, ext, truth, arm, mse_arm in [
        (axs[0], blue_extracted, blue_truth, "blue", bg_ap_mse_blue),
        (axs[1], red_extracted, red_truth, "red", bg_ap_mse_red),
    ]:
        n = min(ext.size, truth.size)
        x = np.arange(n)
        ax.plot(x, truth[:n], color="black", lw=1.0, label="bg truth (gal+sky)")
        ax.plot(x, ext[:n], color="steelblue", lw=1.0, ls="--", label="fitted bg (1px ap)")
        mse_s = f"{mse_arm:.4g}" if mse_arm is not None and np.isfinite(mse_arm) else "n/a"
        ax.set_title(f"{arm}: 1px aperture background  MSE={mse_s}")
        ax.set_xlabel("dispersion pixel")
        ax.set_ylabel("flux")
        ax.legend(fontsize=8)
    mse_all = f"{bg_ap_mse:.4g}" if bg_ap_mse is not None and np.isfinite(bg_ap_mse) else "n/a"
    fig.suptitle(f"{tag}  bg_ap_mse={mse_all}  w={width_px:.1f}px", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _sky_line_band_masks(
    n: int,
    peaks: tuple[int, ...] | list[int],
    *,
    line_half_width: int = 1,
    near_inner: int = 3,
    near_outer: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    on = np.zeros(n, dtype=bool)
    near = np.zeros(n, dtype=bool)
    lw = max(0, int(line_half_width))
    ni = max(lw + 1, int(near_inner))
    no = max(ni, int(near_outer))
    for p in peaks:
        pi = int(p)
        for d in range(-lw, lw + 1):
            j = pi + d
            if 0 <= j < n:
                on[j] = True
        for d in range(ni, no + 1):
            for j in (pi - d, pi + d):
                if 0 <= j < n and not on[j]:
                    near[j] = True
    return on, near


def plot_sky_line_residual(
    *,
    tag: str,
    b_spec: np.ndarray,
    r_spec: np.ndarray,
    b_truth: np.ndarray,
    r_truth: np.ndarray,
    peaks_b: tuple[int, ...] | list[int],
    peaks_r: tuple[int, ...] | list[int],
    out_path: str,
    sky_line_ratio: float | None = None,
    sky_line_ratio_loss: float | None = None,
) -> None:
    """SN spectrum residual at arm-specific sky-line peaks (RMS ratio diagnostic)."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 4), sharey=False)

    for ax, ext, truth, peaks, arm in [
        (axs[0], b_spec, b_truth, peaks_b, "blue"),
        (axs[1], r_spec, r_truth, peaks_r, "red"),
    ]:
        n = min(ext.size, truth.size)
        x = np.arange(n)
        res = ext[:n] - truth[:n]
        on_mask, near_mask = _sky_line_band_masks(n, peaks)
        if np.any(on_mask):
            ax.axvspan(
                np.where(on_mask)[0].min(),
                np.where(on_mask)[0].max(),
                color="gold",
                alpha=0.12,
                label="on-line RMS band",
            )
        if np.any(near_mask):
            for idx in np.where(near_mask)[0]:
                ax.axvspan(idx - 0.45, idx + 0.45, color="lightgray", alpha=0.35)
        ax.plot(x, truth[:n], color="black", lw=0.8, alpha=0.6, label="truth")
        ax.plot(x, ext[:n], color="steelblue", lw=0.8, ls="--", label="extracted")
        if peaks:
            pk = [p for p in peaks if 0 <= int(p) < n]
            ax.scatter(pk, truth[pk], c="lime", s=18, zorder=5, label="sky peaks")
            ax.scatter(pk, ext[pk], c="orange", s=18, zorder=5)
        ax2 = ax.twinx()
        ax2.plot(x, res, color="crimson", lw=0.7, alpha=0.85, label="residual")
        ax2.axhline(0.0, color="gray", lw=0.5)
        ax.set_title(f"{arm}: SN residual (RMS_on / RMS_off train term)")
        ax.set_xlabel("dispersion pixel")
        ax.set_ylabel("flux")
        ax2.set_ylabel("residual", color="crimson")
        ax.legend(loc="upper left", fontsize=7)

    ratio_s = (
        f"{sky_line_ratio:.4g}"
        if sky_line_ratio is not None and np.isfinite(sky_line_ratio)
        else "n/a"
    )
    loss_s = (
        f"{sky_line_ratio_loss:.4g}"
        if sky_line_ratio_loss is not None and np.isfinite(sky_line_ratio_loss)
        else "n/a"
    )
    fig.suptitle(
        f"{tag}  sky_line_ratio={ratio_s} (ideal 1)  loss={loss_s}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_population_plots(records: list[dict], diag_dir: str, tag: str = "stage4") -> str:
    os.makedirs(diag_dir, exist_ok=True)
    if not records:
        return ""
    slim = []
    for r in records:
        slim.append({k: v for k, v in r.items() if not str(k).startswith("_")})
    df = pd.DataFrame(slim)
    csv_path = os.path.join(diag_dir, f"{tag}_population.csv")
    df.to_csv(csv_path, index=False)
    for col in (
        "spec_loss",
        "shape",
        "reg",
        "neg",
        "neg_resid",
        "oversub",
        "sn",
        "gal_bg_abs",
        "gal_ap_shape_loss",
        "gal_ap_block_residual",
        "gal_ap_bias",
        "gal_ap_sn_leak",
        "gal_ap_mse",
        "bg_full_mse",
        "bg_hf_roughness",
        "bg_center_column_loss",
        "bg_band_width_penalty",
        "band_lo_px",
        "band_hi_px",
        "sky_line_ratio",
        "sky_line_ratio_loss",
        "frac_neg_raw",
        "stage5_loss",
        "L_shape",
        "L_flux",
        "flux_ratio",
        "ap_low",
        "ap_high",
        "flux_skipped",
    ):
        if col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        raw = df[col]
        # Bool diagnostics (e.g. flux_skipped) should not go through numeric hist bins.
        if pd.api.types.is_bool_dtype(raw):
            counts = raw.value_counts(dropna=False)
            labels = [str(v) for v in counts.index.tolist()]
            ax.bar(labels, counts.values, alpha=0.85)
            ax.set_ylabel("count")
        else:
            vals = pd.to_numeric(raw, errors="coerce").dropna()
            vals = vals[np.isfinite(vals.values)]
            if len(vals):
                ax.hist(vals.values, bins=30, alpha=0.85)
        ax.set_title(f"{tag}: {col}")
        fig.savefig(os.path.join(diag_dir, f"{tag}_hist_{col}.png"), dpi=120)
        plt.close(fig)
    if "spec_loss" in df.columns and "b_spread" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = pd.to_numeric(df["b_spread"], errors="coerce")
        y = pd.to_numeric(df["spec_loss"], errors="coerce")
        ok = np.isfinite(x.values) & np.isfinite(y.values)
        ax.scatter(x[ok], y[ok], s=12, alpha=0.6)
        ax.set_xlabel("b_sample span (b3-b0)")
        ax.set_ylabel("spec_loss")
        fig.savefig(os.path.join(diag_dir, f"{tag}_scatter_spec_vs_bspread.png"), dpi=120)
        plt.close(fig)
    if "stage5_loss" in df.columns and "ap_low" in df.columns and "ap_high" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        ap_width = pd.to_numeric(df["ap_low"], errors="coerce") + pd.to_numeric(
            df["ap_high"], errors="coerce"
        )
        loss = pd.to_numeric(df["stage5_loss"], errors="coerce")
        ok = np.isfinite(ap_width.values) & np.isfinite(loss.values)
        ax.scatter(ap_width[ok], loss[ok], s=12, alpha=0.6)
        ax.set_xlabel("aperture width (ap_low + ap_high) [px]")
        ax.set_ylabel("stage5_loss")
        fig.savefig(os.path.join(diag_dir, f"{tag}_scatter_loss_vs_ap_width.png"), dpi=120)
        plt.close(fig)
    return csv_path


def save_history_curve(history: list[dict], path: str) -> None:
    if not history:
        return
    import json

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
    keys = [k for k in history[0] if k.startswith("val_") or k.startswith("train_")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in keys:
        if k == "epoch":
            continue
        ys = [h[k] for h in history if k in h]
        if ys:
            ax.plot(range(1, len(ys) + 1), ys, label=k)
    ax.legend(fontsize=7)
    ax.set_xlabel("epoch")
    fig.savefig(path, dpi=120)
    plt.close(fig)
