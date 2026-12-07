"""
Diagnostics for residual gate evaluation.

Per observation: blue + red arms with trace sample points, Legendre fit, fit residuals,
2D zoom overlays, and gate residuals vs simulator truth.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ai_extract.training.apall_trace import TraceFindResult
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.residual_gates import SpectrumGateResult


def _obs_tag(blue_image: str, base_idx: int) -> str:
    m = re.search(r"obs(\d+)", str(blue_image))
    if m:
        return f"obs{int(m.group(1)):04d}"
    return f"idx{base_idx:04d}"


def _arm_trace_fit_panels(
    ax_trace,
    ax_fit_res,
    *,
    arm: str,
    trace: TraceFindResult,
    y_true: np.ndarray,
    color: str,
) -> None:
    """Sample points (+), fit outliers (diamond), Legendre spine, fit residuals at samples."""
    nx = y_true.size
    x_grid = np.arange(nx, dtype=np.float64)
    xs = trace.x_samples
    ys = trace.y_samples
    mask = trace.fit_mask
    fit_res = trace.sample_fit_residuals

    ax_trace.plot(x_grid, y_true, color="0.25", lw=1.4, ls="--", label=f"True ({arm})")
    ax_trace.plot(x_grid, trace.y_spine, color=color, lw=1.6, label=f"Legendre fit ({arm})")

    if xs.size:
        inlier = mask.astype(bool)
        if np.any(inlier):
            ax_trace.plot(
                xs[inlier],
                ys[inlier],
                marker="+",
                ls="None",
                color=color,
                ms=10,
                mew=1.8,
                label=f"Samples ({arm})",
            )
        outlier = ~inlier
        if np.any(outlier):
            ax_trace.plot(
                xs[outlier],
                ys[outlier],
                marker="D",
                ls="None",
                color="orangered",
                ms=6,
                mew=1.2,
                label=f"Excluded from fit ({arm})",
            )

    ax_trace.set_ylabel("y (px)")
    ax_trace.legend(loc="best", fontsize=7, ncol=2)
    ax_trace.grid(True, alpha=0.3)
    ax_trace.set_title(f"{arm} arm: samples + Legendre fit")

    if xs.size and fit_res.size:
        inlier = mask.astype(bool)
        if np.any(inlier):
            ax_fit_res.plot(xs[inlier], fit_res[inlier], marker="+", ls="None", color=color, ms=9, mew=1.6)
        if np.any(~inlier):
            ax_fit_res.plot(
                xs[~inlier],
                fit_res[~inlier],
                marker="D",
                ls="None",
                color="orangered",
                ms=6,
            )
        ax_fit_res.axhline(0.0, color="gray", lw=0.8)
    ax_fit_res.set_ylabel("sample − fit (px)")
    ax_fit_res.set_xlabel("Dispersion column (pixel)")
    ax_fit_res.grid(True, alpha=0.3)
    ax_fit_res.set_title(f"{arm} arm: fit residuals at sample columns")


def plot_gate_truth_residual_panels(
    result: SpectrumGateResult,
    *,
    out_path: str,
) -> None:
    """Per-column |pred spine − true| (gate metric) for both arms."""
    nx = result.residuals.size
    x = np.arange(nx, dtype=np.float64)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    if result.y_true_b is not None and result.y_pred_b is not None:
        axes[0].plot(x, result.y_true_b, "k-", lw=1.2, label="True (blue)")
        axes[0].plot(x, result.y_pred_b, color="tab:blue", lw=1.2, ls="--", label="Pred spine (blue)")
    if result.y_true_r is not None and result.y_pred_r is not None:
        axes[0].plot(x, result.y_true_r, color="0.45", lw=1.0, label="True (red)")
        axes[0].plot(x, result.y_pred_r, color="tab:red", lw=1.0, ls="--", label="Pred spine (red)")

    axes[0].axhline(result.center_y, color="gray", ls=":", lw=1, alpha=0.7, label="Anchor center_y")
    axes[0].set_ylabel("y (px)")
    axes[0].legend(loc="best", fontsize=7)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Spine vs simulator truth (Legendre eval at all columns)")

    axes[1].plot(x, result.residuals, color="tab:purple", lw=1.2)
    axes[1].axhline(0.2, color="green", ls="--", alpha=0.6, label="0.2 px (80% gate)")
    axes[1].axhline(0.3, color="orange", ls="--", alpha=0.6, label="0.3 px (90% gate)")
    axes[1].axhline(1.0, color="red", ls="--", alpha=0.6, label="1.0 px (95% gate)")
    axes[1].set_ylabel("|pred − true| (px)")
    axes[1].legend(loc="best", fontsize=7)
    axes[1].grid(True, alpha=0.3)

    fail_bits = []
    if result.fail_80:
        fail_bits.append("80%")
    if result.fail_90:
        fail_bits.append("90%")
    if result.fail_95:
        fail_bits.append("95%")
    if result.fail_100:
        fail_bits.append("100%")
    fail_txt = ", ".join(fail_bits) if fail_bits else "pass"

    axes[2].axis("off")
    axes[2].text(
        0.02,
        0.85,
        (
            f"{result.obs_tag}  max={result.max_residual:.3f} px\n"
            f"frac<0.2={result.frac_below_0_2:.2%}  frac<0.3={result.frac_below_0_3:.2%}\n"
            f"gates: {fail_txt}"
        ),
        fontsize=10,
        va="top",
        transform=axes[2].transAxes,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_arm_apall_detail(
    *,
    arm: str,
    trace: TraceFindResult,
    y_true: np.ndarray,
    img: np.ndarray,
    center_y: float,
    out_trace_path: str,
    out_2d_path: str,
    y_half_window: float = 10.0,
) -> None:
    """Two-panel trace fit + 2D zoom for one arm."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    _arm_trace_fit_panels(
        axes[0],
        axes[1],
        arm=arm,
        trace=trace,
        y_true=y_true,
        color="tab:blue" if arm == "blue" else "tab:red",
    )
    fig.suptitle(f"{arm} arm: apall trace samples and Legendre fit", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_trace_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    plot_sky_sub_2d_trace_overlay(
        trace=trace,
        y_true=y_true,
        img=img,
        center_y=center_y,
        arm=arm,
        out_path=out_2d_path,
        y_half_window=y_half_window,
    )


def plot_sky_sub_2d_trace_overlay(
    *,
    trace: TraceFindResult,
    y_true: np.ndarray,
    img: np.ndarray,
    center_y: float,
    arm: str,
    out_path: str,
    y_half_window: float = 10.0,
) -> None:
    """Sky-subtracted 2D with true spine, Legendre fit, and sample points only."""
    if img.ndim == 3:
        frame = arm_science_channel(img, arm)
    else:
        frame = np.asarray(img, dtype=np.float64)
    ny, nx = frame.shape
    cy = float(center_y)
    y0 = int(max(0, np.floor(cy - y_half_window)))
    y1 = int(min(ny - 1, np.ceil(cy + y_half_window)))
    crop = frame[y0 : y1 + 1, :]
    extent = [0, nx, y0, y1]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    vmin, vmax = np.percentile(crop, [2, 99.5])
    ax.imshow(crop, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)

    x_grid = np.arange(nx, dtype=np.float64)
    ax.plot(x_grid, y_true, color="white", lw=2, ls="--", label="True spine")
    ax.plot(x_grid, trace.y_spine, color="cyan", lw=2, ls="-", label="Legendre fit")

    xs = trace.x_samples
    ys = trace.y_samples
    mask = trace.fit_mask.astype(bool)
    if xs.size:
        if np.any(mask):
            ax.plot(xs[mask], ys[mask], marker="+", ls="None", color="lime", ms=12, mew=2, label="Samples")
        if np.any(~mask):
            ax.plot(
                xs[~mask],
                ys[~mask],
                marker="D",
                ls="None",
                color="orangered",
                ms=7,
                label="Excluded from fit",
            )

    ax.set_xlabel("Dispersion (pixel)")
    ax.set_ylabel("Spatial y (pixel)")
    ax.set_title(f"{arm} arm: column-skysub 2D (center_y ± {y_half_window:.0f} px)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_outlier_bundle(
    result: SpectrumGateResult,
    blue_tensor,
    red_tensor,
    *,
    out_parent: str,
    blue_image: str = "",
    trace_blue: TraceFindResult | None = None,
    trace_red: TraceFindResult | None = None,
) -> str:
    tag = result.obs_tag or _obs_tag(blue_image, result.base_idx)
    out_dir = os.path.join(out_parent, f"diag_{tag}")
    os.makedirs(out_dir, exist_ok=True)

    plot_gate_truth_residual_panels(result, out_path=os.path.join(out_dir, f"{tag}_gate_residual.png"))

    tb = trace_blue or getattr(result, "trace_blue", None)
    tr = trace_red or getattr(result, "trace_red", None)

    def _to_np(t):
        if isinstance(t, np.ndarray):
            return t
        return t.detach().cpu().numpy()

    bnp = _to_np(blue_tensor)
    rnp = _to_np(red_tensor)

    if tb is not None and result.y_true_b is not None:
        plot_arm_apall_detail(
            arm="blue",
            trace=tb,
            y_true=result.y_true_b,
            img=bnp,
            center_y=result.center_y,
            out_trace_path=os.path.join(out_dir, f"{tag}_blue_trace_fit.png"),
            out_2d_path=os.path.join(out_dir, f"{tag}_blue_2d_trace_zoom.png"),
        )
    if tr is not None and result.y_true_r is not None:
        plot_arm_apall_detail(
            arm="red",
            trace=tr,
            y_true=result.y_true_r,
            img=rnp,
            center_y=result.center_y,
            out_trace_path=os.path.join(out_dir, f"{tag}_red_trace_fit.png"),
            out_2d_path=os.path.join(out_dir, f"{tag}_red_2d_trace_zoom.png"),
        )

    return out_dir


def plot_all_spectrum_diagnostics(
    report,
    out_parent: str,
    *,
    which: str = "all",
    max_plots: int = 0,
) -> list[str]:
    """Write diagnostic bundles; default is every spectrum in the report."""
    if which == "80":
        candidates = [s for s in report.spectra if s.fail_80]
    elif which == "90":
        candidates = [s for s in report.spectra if s.fail_90]
    elif which == "outliers":
        candidates = [s for s in report.spectra if s.fail_80 or s.fail_90]
    else:
        candidates = list(report.spectra)

    candidates.sort(key=lambda s: -s.max_residual)
    if max_plots > 0:
        candidates = candidates[:max_plots]

    out_dirs: list[str] = []
    for s in candidates:
        blue = getattr(s, "_blue_batch", None)
        red = getattr(s, "_red_batch", None)
        if blue is None or red is None:
            continue
        out_dirs.append(
            plot_outlier_bundle(
                s,
                blue[0],
                red[0],
                out_parent=out_parent,
                trace_blue=getattr(s, "trace_blue", None),
                trace_red=getattr(s, "trace_red", None),
            )
        )
    return out_dirs
