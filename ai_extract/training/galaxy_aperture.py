"""Galaxy flux inside the SN aperture (synthetic truth + extraction comparison)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from ai_extract.extraction import aperture_coverage

from ai_extract.training.stage4_extraction import resolve_mixed_id_path
from ai_extract.utils.aperture_extraction import (
    EXTRACTION_SUM,
    aperture_profile_weights,
    extract_spectrum_from_profile,
    resolve_psf_sigma,
)

# Must match Stage 4 training aperture when writing truth at generation time.
GAL_AP_TRUTH_WIDTH_PX = 1.0


def _truncated_gaussian_psf(
    y: np.ndarray,
    center_positions: np.ndarray,
    sigma: float,
    *,
    nsig: float = 3.0,
) -> np.ndarray:
    dy = y[:, None] - center_positions[None, :]
    profile = ndtr((dy+.5)/sigma) - ndtr((dy-.5)/sigma)
    return profile / profile.sum(axis=0, keepdims=True)


def _aperture_kwargs_from_width(
    width_px: float,
    *,
    psf_sigma: float | None = None,
) -> tuple[float, float, float]:
    half = float(width_px) / 2.0
    sigma = float(psf_sigma) if psf_sigma is not None else float(width_px)
    return half, half, sigma


def aperture_flux_from_profile(
    *,
    spec: np.ndarray,
    object_trace: np.ndarray,
    aperture_trace: np.ndarray,
    profile_fwhm_pix: float,
    ny: int,
    aperture_width_px: float = GAL_AP_TRUTH_WIDTH_PX,
    ap_low: float | None = None,
    ap_high: float | None = None,
    fudge: float = 1.0,
    psf_nsig: float = 3.0,
    extraction_method: str = EXTRACTION_SUM,
) -> np.ndarray:
    """
    Noiseless flux in the extraction aperture at each dispersion pixel.

    Independently integrates known component pixels; never calls the extraction kernel.
    """
    spec = np.asarray(spec, dtype=np.float64).ravel() * float(fudge)
    object_trace = np.asarray(object_trace, dtype=np.float64).ravel()
    aperture_trace = np.asarray(aperture_trace, dtype=np.float64).ravel()
    if not (spec.size == object_trace.size == aperture_trace.size):
        raise ValueError("spec, object_trace, and aperture_trace must have equal length")
    y = np.arange(int(ny), dtype=np.float64)
    sigma = float(profile_fwhm_pix) / 2.355
    psf = _truncated_gaussian_psf(y, object_trace, sigma, nsig=psf_nsig)
    model_2d = psf * spec[None, :]

    if ap_low is None or ap_high is None:
        ap_low, ap_high, psf_sigma = _aperture_kwargs_from_width(
            aperture_width_px, psf_sigma=aperture_width_px
        )
    else:
        ap_low = float(ap_low)
        ap_high = float(ap_high)
        psf_sigma = resolve_psf_sigma(
            {"width": aperture_width_px, "seeing_fwhm_pix": profile_fwhm_pix},
            ap_low,
            ap_high,
        )

    # Independent synthetic truth: integrate the known noiseless pixels directly.
    ycol = y[:, None]
    low, high = aperture_trace[None, :] - ap_low, aperture_trace[None, :] + ap_high
    coverage = np.clip(np.minimum(ycol+.5, high) - np.maximum(ycol-.5, low), 0., 1.)
    if extraction_method == EXTRACTION_SUM:
        return (coverage * model_2d).sum(axis=0)
    # Profile-flux reference for a source centered on its own trace.
    if not np.allclose(object_trace, aperture_trace):
        raise ValueError("Total-source truth requires the object's own trace")
    return spec.copy()


def sn_ap_truth_from_profile(
    *,
    sn_spec: np.ndarray,
    sn_trace: np.ndarray,
    seeing_fwhm_pix: float,
    ny: int,
    fudge: float = 1.0,
    aperture_width_px: float = GAL_AP_TRUTH_WIDTH_PX,
    ap_low: float | None = None,
    ap_high: float | None = None,
    psf_nsig: float = 3.0,
    extraction_method: str = EXTRACTION_SUM,
) -> np.ndarray:
    """Expected SN-only flux in the object aperture (noiseless, includes PSF fudge)."""
    return aperture_flux_from_profile(
        spec=sn_spec,
        object_trace=sn_trace,
        aperture_trace=sn_trace,
        profile_fwhm_pix=seeing_fwhm_pix,
        ny=ny,
        aperture_width_px=aperture_width_px,
        ap_low=ap_low,
        ap_high=ap_high,
        fudge=fudge,
        psf_nsig=psf_nsig,
        extraction_method=extraction_method,
    )


def gal_ap_truth_from_profile(
    *,
    gal_spec: np.ndarray,
    sn_trace: np.ndarray,
    gal_trace: np.ndarray,
    gal_fwhm_pix: float,
    ny: int,
    aperture_width_px: float = GAL_AP_TRUTH_WIDTH_PX,
    ap_low: float | None = None,
    ap_high: float | None = None,
    gal_psf_nsig: float = 3.0,
    extraction_method: str = EXTRACTION_SUM,
) -> np.ndarray:
    """
    Noiseless galaxy flux in the SN aperture at each dispersion pixel.

    SN and galaxy share the same trace shape (parallel offsets). At each column,
    integrate the known truncated-Gaussian galaxy profile against the aperture
    centered on the SN trace — no Poisson draw and no 2D realization.
    """
    return aperture_flux_from_profile(
        spec=gal_spec,
        object_trace=gal_trace,
        aperture_trace=sn_trace,
        profile_fwhm_pix=gal_fwhm_pix,
        ny=ny,
        aperture_width_px=aperture_width_px,
        ap_low=ap_low,
        ap_high=ap_high,
        fudge=1.0,
        psf_nsig=gal_psf_nsig,
        extraction_method=extraction_method,
    )


def aperture_flux_2d(
    image: np.ndarray,
    trace_center_y: np.ndarray,
    width_px: float,
    *,
    ap_low: float | None = None,
    ap_high: float | None = None,
    psf_sigma: float | None = None,
    extraction_method: str = EXTRACTION_SUM,
) -> np.ndarray:
    """Aperture sum / Horne extract per column (same rules as ``simple_apall``)."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"expected 2D image, got {img.shape}")
    ny, nx = img.shape
    trace = np.asarray(trace_center_y, dtype=np.float64).reshape(-1)
    if trace.size != nx:
        raise ValueError(f"trace length {trace.size} != nx {nx}")
    if ap_low is None or ap_high is None:
        ap_low, ap_high, psf_sigma = _aperture_kwargs_from_width(width_px, psf_sigma=psf_sigma or width_px)
    else:
        psf_sigma = float(psf_sigma) if psf_sigma is not None else float(width_px)
    y = np.arange(ny, dtype=np.float64)
    normalize = extraction_method == EXTRACTION_SUM
    profile = aperture_profile_weights(
        y,
        trace,
        ap_low,
        ap_high,
        psf_sigma,
        normalize=normalize,
    )
    var = np.ones_like(img)
    spectrum, _ = extract_spectrum_from_profile(img, var, profile, method=extraction_method,
        coverage=aperture_coverage(ny, trace, ap_low, ap_high))
    return spectrum


def gal_ap_truth_relpath(arm: str, obs_id: str) -> str:
    return os.path.join("truth_spectra", f"{obs_id}{arm[0].lower()}_galap_w{GAL_AP_TRUTH_WIDTH_PX:.1f}.txt")


def save_gal_ap_truth_txt(path: str, wavelengths: np.ndarray, gal_ap: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savetxt(path, np.column_stack([wavelengths, gal_ap]), fmt="%.6e %.6e")


def load_gal_ap_truth(root_dir: str, rel_path: str) -> np.ndarray:
    """Noiseless galaxy flux in the SN object aperture (1 px, analytic profile integral)."""
    p = resolve_mixed_id_path(root_dir, rel_path)
    return np.loadtxt(p)[:, 1].astype(np.float64)


def load_bg_truth_2d(root_dir: str, rel_path: str) -> np.ndarray:
    """Synthetic ``(galaxy + sky)`` truth image (noiseless expected counts)."""
    from astropy.io import fits

    p = resolve_mixed_id_path(root_dir, rel_path)
    return np.asarray(fits.getdata(p), dtype=np.float64)


def simulator_trace_pair_from_row(row, arm: str, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """SN and galaxy per-column trace y (simulator convention)."""
    from ai_extract.synthetic.generate import legendre_trace

    prefix = "trace_b" if str(arm).lower().startswith("b") else "trace_r"
    x_norm = np.linspace(-1.0, 1.0, int(nx))
    off = legendre_trace(
        x_norm,
        0.0,
        float(row[f"{prefix}_b"]),
        float(row[f"{prefix}_c"]),
        float(row[f"{prefix}_d"]),
    )
    sn_trace = float(row["sn_pos"]) + off
    gal_trace = float(row["gal_pos"]) + off
    return sn_trace, gal_trace


def gal_fwhm_pix_from_row(row) -> float:
    """Galaxy FWHM in pixels from label ``gal_width_pix`` (arcsec in synthetic labels)."""
    from ai_extract.synthetic.generate import PIXEL_SCALE

    width = float(row.get("gal_width_pix", 15.0) if hasattr(row, "get") else 15.0)
    return max(width, 0.5)


def seeing_fwhm_pix_from_row(row) -> float:
    """Seeing FWHM in pixels from label ``seeing_arcsec``."""
    from ai_extract.synthetic.generate import PIXEL_SCALE

    seeing_arcsec = float(row.get("seeing_arcsec", 2.0) if hasattr(row, "get") else 2.0)
    return max(seeing_arcsec / PIXEL_SCALE, 0.5)


def convolved_gal_sigma_eff(gal_fwhm_pix: float, seeing_fwhm_pix: float) -> float:
    """Quadrature sum of galaxy and PSF sigmas (Gaussian ⊗ Gaussian)."""
    sigma_gal = max(float(gal_fwhm_pix) / 2.355, 1e-9)
    sigma_psf = max(float(seeing_fwhm_pix) / 2.355, 1e-9)
    return float(np.sqrt(sigma_gal * sigma_gal + sigma_psf * sigma_psf))


def convolved_gal_profile(
    y: np.ndarray | float,
    gal_center_y: float,
    gal_fwhm_pix: float,
    seeing_fwhm_pix: float,
    *,
    psf_nsig: float = 3.0,
) -> np.ndarray:
    """
    Galaxy spatial profile: intrinsic Gaussian convolved with PSF.

    ``a * convolved_gal_profile`` matches ``a/(σ√2π) exp(-0.5((y-μ)/σ_gal)²) * PSF``
    when both components are Gaussians (σ_eff = √(σ_gal² + σ_psf²)).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    sigma_eff = convolved_gal_sigma_eff(gal_fwhm_pix, seeing_fwhm_pix)
    dy = y_arr - float(gal_center_y)
    prof = (1.0 / (sigma_eff * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * (dy / sigma_eff) ** 2)
    prof *= np.abs(dy) <= float(psf_nsig) * sigma_eff
    if np.ndim(y) == 0:
        return prof.reshape(())
    return prof


def sky_truth_2d_from_row(
    *,
    data_root: str,
    row,
    arm: str,
    sn_trace: np.ndarray,
    width_px: float,
) -> np.ndarray | None:
    """Load the independently saved synthetic sky component; no host reconstruction."""
    rel = str(row.get(f"{arm}_bg_truth", ""))
    if not rel or rel == "nan":
        raise ValueError("Missing synthetic component provenance")
    return load_bg_truth_2d(data_root, rel.replace("_bg.fits", "_sky.fits"))


def load_bg_truth_aperture_1d(
    root_dir: str,
    rel_path: str,
    trace_y: np.ndarray,
    width_px: float,
    *,
    ap_low: float | None = None,
    ap_high: float | None = None,
) -> np.ndarray:
    """Horne sum of synthetic ``(galaxy + sky)`` truth along the SN trace."""
    bg2d = load_bg_truth_2d(root_dir, rel_path)
    return aperture_flux_2d(bg2d, trace_y, width_px, ap_low=ap_low, ap_high=ap_high)


def galaxy_background_metrics(
    *,
    sn_truth: np.ndarray,
    sn_extracted: np.ndarray,
    gal_ap_truth: np.ndarray,
) -> dict[str, float]:
    """
    Compare galaxy *removed by extraction* vs true galaxy in the same fixed aperture.

    If extraction does not perfectly remove galaxy, the extracted spectrum will contain
    leftover galaxy flux: ``sn_extracted = sn_truth + gal_leftover``.

    Therefore:
      gal_leftover = sn_extracted - sn_truth
      gal_removed  = gal_ap_truth - gal_leftover = sn_truth + gal_ap_truth - sn_extracted
    """
    t = np.asarray(sn_truth, dtype=np.float64).ravel()
    e = np.asarray(sn_extracted, dtype=np.float64).ravel()
    g = np.asarray(gal_ap_truth, dtype=np.float64).ravel()
    n = min(t.size, e.size, g.size)
    if n < 3:
        return {"gal_bg_n": float(n), "gal_bg_abs": float("nan"), "gal_bg_rel": float("nan"), "gal_bg_bias": float("nan")}
    t, e, g = t[:n], e[:n], g[:n]
    gal_removed = t + g - e
    err = gal_removed - g
    denom = np.abs(g) + 1e-6
    return {
        "gal_bg_n": float(n),
        "gal_bg_abs": float(np.mean(np.abs(err))),
        "gal_bg_rel": float(np.mean(np.abs(err) / denom)),
        "gal_bg_bias": float(np.mean(err)),
        "gal_ap_truth_mean": float(np.mean(np.abs(g))),
        "gal_ap_removed_mean": float(np.mean(np.abs(gal_removed))),
    }
