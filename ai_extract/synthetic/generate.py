"""
In-process synthetic 2D spectrograph image generation.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter1d

from ai_extract.training.galaxy_aperture import (
    GAL_AP_TRUTH_WIDTH_PX,
    gal_ap_truth_from_profile,
    sn_ap_truth_from_profile,
)

PIXEL_SCALE = 0.425  # arcsec/pixel
GAL_SPEC_TRUTH_SUFFIX = "_galspec.txt"
SKY_SPEC_TRUTH_SUFFIX = "_skyspec.txt"


@dataclass
class GenerationConfig:
    sn_spectrum_path: str
    gal_spectrum_path: str
    sky_spectrum_path: str
    sensitivity_path: str
    output_fits: str
    truth_fits: str
    wave_start: float
    wave_end: float
    x_size: int = 1200
    y_size: int = 160
    sn_pos: float | None = None
    gal_pos: float | None = None
    sn_scale: float = 1.0
    snr: float = 10.0  # legacy metadata only; noise follows Poisson + read noise
    read_noise: float = 3.0
    sn_gal_ratio: float = 1.0
    sky_ratio: float = 1.0
    gal_width: float = 2.5
    seeing: float = 2.5
    trace_a: float = 0.0
    trace_b: float = 0.0
    trace_c: float = 0.0
    trace_d: float = 0.0
    rng: np.random.Generator | None = None
    include_galaxy: bool = True
    sky_mode: str = "tilt"  # "column" (vertical lines) | "tilt"
    sky_tilt_span_px: float = 0.5  # max |dx| row 0 -> ny-1 when sky_mode=tilt
    metadata_scenario: str = ""


@dataclass
class GenerationResult:
    image: np.ndarray
    variance: np.ndarray
    source_2d: np.ndarray
    host_2d: np.ndarray
    sky_2d: np.ndarray
    truth_1d: np.ndarray
    wavelengths: np.ndarray
    sn_pos: float
    gal_pos: float
    trace_coeffs: dict[str, float]
    gal_ap_1d: np.ndarray | None = None
    bg_truth_2d: np.ndarray | None = None
    gal_spec_1d: np.ndarray | None = None
    sky_spectrum_counts_1d: np.ndarray | None = None
    total_sn_flux: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def legendre_trace(x_norm: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    trace = (
        a * 1.0
        + b * x_norm
        + c * 0.5 * (3.0 * x_norm**2 - 1.0)
        + d * 0.5 * (5.0 * x_norm**3 - 3.0 * x_norm)
    )
    return trace - np.mean(trace)


def truncated_gaussian_psf(y: np.ndarray, center_positions: np.ndarray, sigma: float, nsig: float = 3.0) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("Seeing sigma must be positive")
    dy = y[:, None] - center_positions[None, :]
    psf = ndtr((dy + .5) / sigma) - ndtr((dy - .5) / sigma)
    # Detector-captured flux definition; no empirical seeing-dependent multiplier.
    return psf / psf.sum(axis=0, keepdims=True)


def expected_inject_1d_into_2d(
    spec: np.ndarray,
    spatial_pos: float,
    spatial_size: int,
    seeing_fwhm_pix: float,
    trace: np.ndarray | None = None,
    fudge: float = 1.0,
) -> np.ndarray:
    """Synthetic injection: detector-normalized pixel-integrated Gaussian times spectrum."""
    ny, nx = spatial_size, len(spec)
    sigma = seeing_fwhm_pix / 2.355
    y = np.arange(ny, dtype=np.float64)
    if trace is None:
        center_positions = spatial_pos * np.ones(nx)
    else:
        center_positions = trace
    psf = truncated_gaussian_psf(y, center_positions, sigma)
    return psf * spec * fudge


def inject_1d_into_2d(
    spec: np.ndarray,
    spatial_pos: float,
    spatial_size: int,
    seeing_fwhm_pix: float,
    trace: np.ndarray | None = None,
    fudge: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    image = expected_inject_1d_into_2d(
        spec, spatial_pos, spatial_size, seeing_fwhm_pix, trace=trace, fudge=fudge
    )
    lam = np.maximum(image, 0.0)
    return rng.poisson(lam).astype(np.float64)


def sky_read_noise(
    mean: float,
    std: float,
    min_val: float,
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    ny, nx = shape
    noise = rng.normal(mean, std, size=(ny, nx))
    return noise.astype(np.float32)  # signed read noise; never clipped


def build_tilted_sky_image(sky_spectrum_counts: np.ndarray, ny: int, nx: int) -> np.ndarray:
    return build_tilted_sky_image_fast(sky_spectrum_counts, ny, nx)


def build_tilted_sky_image_fast(
    sky_spectrum_counts: np.ndarray,
    ny: int,
    nx: int,
    *,
    tilt_span_px: float = 0.5,
) -> np.ndarray:
    """Vectorized sky row shifts; ``tilt_span_px`` is |dx| from row 0 to row ny-1."""
    y_indices = np.arange(ny)
    span = float(tilt_span_px)
    tilt_offsets = -span * (y_indices / max(ny - 1, 1))
    out = np.zeros((ny, nx), dtype=np.float64)
    x_src = np.arange(nx)
    spec = np.asarray(sky_spectrum_counts, dtype=np.float64).ravel()
    if spec.size != nx:
        spec = np.interp(np.linspace(0, 1, nx), np.linspace(0, 1, spec.size), spec)
    for i in range(ny):
        out[i] = np.interp(x_src + tilt_offsets[i], x_src, spec, left=0, right=0)
    return out


def build_sky_image_2d(
    sky_spectrum_counts: np.ndarray,
    ny: int,
    nx: int,
    *,
    sky_mode: str,
    tilt_span_px: float = 0.5,
) -> np.ndarray:
    mode = str(sky_mode).strip().lower()
    if mode == "column":
        return build_column_sky_image(sky_spectrum_counts, ny, nx)
    return build_tilted_sky_image_fast(
        sky_spectrum_counts, ny, nx, tilt_span_px=float(tilt_span_px)
    )


# Largest ``sky_tilt_span_px`` used in synthetic data (soft regime upper bound).
SKY_TILT_SPAN_PX_MAX = 2.0


def sky_row_lag_extent_px(
    sky_tilt_span_px: float,
    ny: int,
    *,
    edge_margin: int = 5,
) -> float:
    """
    Max |dispersion lag| between skyline extraction rows for a tilted sky.

    Matches ``build_tilted_sky_image_fast``: row offset is
    ``-sky_tilt_span_px * y / (ny - 1)``, so lag between rows separated by
    ``(ny - 1 - 2 * edge_margin)`` is ``|sky_tilt_span_px| * dy / (ny - 1)``.
    """
    if ny < 2:
        return 0.0
    dy = max(0, (ny - 1) - 2 * int(edge_margin))
    return abs(float(sky_tilt_span_px)) * float(dy) / float(ny - 1)


def sky_xcorr_max_lag_px(
    ny: int,
    *,
    edge_margin: int = 5,
    sky_tilt_span_px_max: float = SKY_TILT_SPAN_PX_MAX,
    overshoot_frac: float = 0.25,
) -> int:
    """Search radius for skyline xcorr: 25% beyond worst-case synthetic tilt."""
    extent = sky_row_lag_extent_px(sky_tilt_span_px_max, ny, edge_margin=edge_margin)
    return max(1, int(np.ceil(extent * (1.0 + float(overshoot_frac)))))


def build_column_sky_image(sky_spectrum_counts: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """
    Sky emission uniform along spatial axis at each wavelength (night-sky lines).

    Matches column-by-column sky subtraction used in profile/center finding.
    """
    spec = np.asarray(sky_spectrum_counts, dtype=np.float64).reshape(1, -1)
    if spec.shape[1] != nx:
        spec = np.interp(np.linspace(0, 1, nx), np.linspace(0, 1, spec.shape[1]), spec).reshape(1, -1)
    return np.broadcast_to(spec, (ny, nx)).copy()


def infer_scenario(sn_gal_ratio: float, sn_pos: float, gal_pos: float) -> str:
    sep = abs(sn_pos - gal_pos)
    if sn_gal_ratio < 0.1:
        tag = "gal_brighter_than_sn"
    elif sn_gal_ratio > 10.0:
        tag = "sn_dominated"
    else:
        tag = "mixed_flux"
    if sep > 10.0:
        tag = f"{tag}_wide_sep"
    if sn_gal_ratio < 0.1 and sep > 5.0:
        tag = "galaxy_trace_candidate"
    return tag


def _interp_spectrum(path: str, wavelengths: np.ndarray) -> np.ndarray:
    data = np.loadtxt(path)
    fn = interp1d(data[:, 0], data[:, 1], bounds_error=False, fill_value=0.0)
    return fn(wavelengths)


def generate_chip(cfg: GenerationConfig) -> GenerationResult:
    if cfg.seeing <= 0 or cfg.gal_width <= 0 or cfg.sn_scale <= 0 or cfg.sn_gal_ratio <= 0 or cfg.sky_ratio < 0 or cfg.read_noise < 0:
        raise ValueError("Invalid synthetic detector parameters")
    rng = cfg.rng or np.random.default_rng()
    ny, nx = cfg.y_size, cfg.x_size
    wavelengths = np.linspace(cfg.wave_start, cfg.wave_end, nx)

    sn_flux = _interp_spectrum(cfg.sn_spectrum_path, wavelengths)
    gal_flux = _interp_spectrum(cfg.gal_spectrum_path, wavelengths)
    sky_flux = _interp_spectrum(cfg.sky_spectrum_path, wavelengths)
    sens = _interp_spectrum(cfg.sensitivity_path, wavelengths)

    sn_counts = np.maximum(sn_flux * sens, 0.)
    sn_factor = np.nanmedian(sn_counts)
    if sn_factor <= 0 or not np.isfinite(sn_factor):
        sn_factor = 1.0
    sn_counts = sn_counts / sn_factor

    gal_med = np.median(gal_flux)
    gal_counts = gal_flux * sens * (np.median(sn_flux) / gal_med if gal_med > 0 else 1.0) / cfg.sn_gal_ratio
    gal_counts = gal_counts / sn_factor

    sn_pos = cfg.sn_pos if cfg.sn_pos is not None else ny // 2 + rng.uniform(-2, 2)
    gal_pos = cfg.gal_pos if cfg.gal_pos is not None else sn_pos + rng.uniform(-10, 10)

    x_norm = np.linspace(-1, 1, nx)
    trace = legendre_trace(x_norm, cfg.trace_a, cfg.trace_b, cfg.trace_c, cfg.trace_d)
    sn_trace = sn_pos + trace
    gal_trace = gal_pos + trace

    seeing_pix = cfg.seeing / PIXEL_SCALE
    gal_width_pix = cfg.gal_width / PIXEL_SCALE
    fudge = 1.0

    sn_image = inject_1d_into_2d(
        cfg.sn_scale * sn_counts, sn_pos, ny, seeing_pix, trace=sn_trace, fudge=fudge, rng=rng
    )
    if cfg.include_galaxy:
        gal_spec = np.maximum(gal_counts, 0.)
        gal_spec *= np.sum(cfg.sn_scale * sn_counts) / (cfg.sn_gal_ratio * max(np.sum(gal_spec), 1e-30))
        gal_image_expected = expected_inject_1d_into_2d(
            gal_spec, gal_pos, ny, gal_width_pix, trace=gal_trace, fudge=1.0
        )
        gal_image = rng.poisson(np.maximum(gal_image_expected, 0.0)).astype(np.float64)
    else:
        gal_spec = np.zeros_like(sn_counts, dtype=np.float64)
        gal_image_expected = np.zeros((ny, nx), dtype=np.float64)
        gal_image = gal_image_expected

    sky_spectrum_smoothed = gaussian_filter1d(sky_flux * sens, 1)
    total_sn_flux = float(np.sum(cfg.sn_scale * sn_counts))
    if np.sum(sky_spectrum_smoothed) > 0:
        sky_spectrum_counts = sky_spectrum_smoothed * (cfg.sky_ratio * total_sn_flux) / (ny * np.sum(sky_spectrum_smoothed))
    else:
        sky_spectrum_counts = np.zeros_like(sn_counts)

    sky_2d = build_sky_image_2d(
        sky_spectrum_counts,
        ny,
        nx,
        sky_mode=cfg.sky_mode,
        tilt_span_px=float(cfg.sky_tilt_span_px),
    )
    tilted_sky = sky_2d
    tilted_sky = np.nan_to_num(tilted_sky, nan=0.0)
    tilted_sky[tilted_sky < 0] = 0.0
    lam = np.maximum(tilted_sky, 0.0)
    sky_poisson = rng.poisson(lam).astype(np.float32)
    read_noise = sky_read_noise(0.0, cfg.read_noise, -np.inf, (ny, nx), rng)
    sky_image = tilted_sky.astype(np.float32) + (sky_poisson - lam.astype(np.float32)) + read_noise

    total_image = sn_image + gal_image + sky_image
    sn_spec = (cfg.sn_scale * sn_counts).astype(np.float64)
    truth_1d = sn_spec.astype(np.float32)  # independent input total spectrum, not an extraction
    source_expected = expected_inject_1d_into_2d(sn_spec, sn_pos, ny, seeing_pix, trace=sn_trace)
    variance = source_expected + gal_image_expected + tilted_sky + cfg.read_noise**2
    image = total_image.astype(np.float32)
    if cfg.include_galaxy:
        gal_ap_1d = gal_ap_truth_from_profile(
            gal_spec=gal_spec,
            sn_trace=sn_trace,
            gal_trace=gal_trace,
            gal_fwhm_pix=gal_width_pix,
            ny=ny,
            aperture_width_px=GAL_AP_TRUTH_WIDTH_PX,
        ).astype(np.float32)
    else:
        gal_ap_1d = np.zeros(nx, dtype=np.float32)
    sky_truth_2d = tilted_sky.astype(np.float32)
    if cfg.include_galaxy:
        bg_truth_2d = (gal_image_expected.astype(np.float32) + sky_truth_2d).astype(np.float32)
    else:
        bg_truth_2d = sky_truth_2d.copy()

    os.makedirs(os.path.dirname(os.path.abspath(cfg.output_fits)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(cfg.truth_fits)) or ".", exist_ok=True)
    header = fits.Header({"BUNIT": "electron", "GAIN": 1.0, "RDNOISE": cfg.read_noise,
                          "INSTRUME": "KAST-SYNTH", "SIMVERS": 2})
    fits.HDUList([fits.PrimaryHDU(image, header=header),
                  fits.ImageHDU(variance.astype(np.float32), name="VARIANCE"),
                  fits.ImageHDU(np.zeros_like(image, dtype=np.uint8), name="MASK")]).writeto(cfg.output_fits, overwrite=False)
    fits.writeto(cfg.truth_fits, truth_1d, overwrite=False)

    trace_coeffs = {
        "trace_a": cfg.trace_a,
        "trace_b": cfg.trace_b,
        "trace_c": cfg.trace_c,
        "trace_d": cfg.trace_d,
    }
    meta = {
        "sn_gal_ratio": cfg.sn_gal_ratio,
        "sky_ratio": cfg.sky_ratio,
        "seeing": cfg.seeing,
        "gal_width_pix": gal_width_pix,
        "scenario": cfg.metadata_scenario or infer_scenario(cfg.sn_gal_ratio, sn_pos, gal_pos),
        "total_sn_flux": total_sn_flux,
        "total_sky_flux": float(np.sum(tilted_sky)),
    }
    return GenerationResult(
        image=image,
        variance=variance, source_2d=source_expected, host_2d=gal_image_expected, sky_2d=tilted_sky,
        truth_1d=truth_1d,
        wavelengths=wavelengths,
        sn_pos=float(sn_pos),
        gal_pos=float(gal_pos),
        trace_coeffs=trace_coeffs,
        gal_ap_1d=gal_ap_1d,
        bg_truth_2d=bg_truth_2d,
        gal_spec_1d=gal_spec if cfg.include_galaxy else np.zeros_like(sn_counts),
        sky_spectrum_counts_1d=np.asarray(sky_spectrum_counts, dtype=np.float64),
        total_sn_flux=total_sn_flux,
        metadata=meta,
    )


@dataclass
class ObservationPairResult:
    index: int
    blue: GenerationResult
    red: GenerationResult
    row: dict[str, Any]


def generate_observation_pair(
    index: int,
    sn_path: str,
    gal_path: str,
    sky_path: str,
    output_dir: str,
    params: dict[str, Any],
    trace_blue: dict[str, float],
    trace_red: dict[str, float],
    rng: np.random.Generator | None = None,
) -> ObservationPairResult:
    """Generate blue+red chips for one observation index (4-digit IDs)."""
    rng = rng or np.random.default_rng()
    obs_id = f"{index:04d}"
    spectra_dir = os.path.join(output_dir, "spectra")
    labels_dir = os.path.join(output_dir, "labels")
    truth_dir = os.path.join(output_dir, "truth_spectra")
    for d in (spectra_dir, labels_dir, truth_dir):
        os.makedirs(d, exist_ok=True)

    common = dict(
        sn_spectrum_path=sn_path,
        gal_spectrum_path=gal_path,
        sky_spectrum_path=sky_path,
        sn_pos=params["sn_pos"],
        gal_pos=params["gal_pos"],
        sn_scale=params["sn_scale"],
        snr=params["snr"],
        sn_gal_ratio=params["sn_gal_ratio"],
        sky_ratio=params["sky_ratio"],
        gal_width=params["gal_width"],
        seeing=params["seeing"],
        y_size=params.get("y_size", 160),
        x_size=params.get("x_size", 1200),
        rng=rng,
        include_galaxy=bool(params.get("include_galaxy", True)),
        sky_mode=str(params.get("sky_mode", "tilt")),
        sky_tilt_span_px=float(params.get("sky_tilt_span_px", 0.5)),
        metadata_scenario=str(params.get("scenario", "")),
    )

    blue_cfg = GenerationConfig(
        **common,
        sensitivity_path=params["blue_sens"],
        wave_start=params["blue_wstart"],
        wave_end=params["blue_wend"],
        output_fits=os.path.join(spectra_dir, f"obs{obs_id}b.fits"),
        truth_fits=os.path.join(labels_dir, f"obs{obs_id}b.fits"),
        trace_a=trace_blue["trace_a"],
        trace_b=trace_blue["trace_b"],
        trace_c=trace_blue["trace_c"],
        trace_d=trace_blue["trace_d"],
    )
    red_cfg = GenerationConfig(
        **common,
        sensitivity_path=params["red_sens"],
        wave_start=params["red_wstart"],
        wave_end=params["red_wend"],
        output_fits=os.path.join(spectra_dir, f"obs{obs_id}r.fits"),
        truth_fits=os.path.join(labels_dir, f"obs{obs_id}r.fits"),
        trace_a=trace_red["trace_a"],
        trace_b=trace_red["trace_b"],
        trace_c=trace_red["trace_c"],
        trace_d=trace_red["trace_d"],
    )
    blue_res = generate_chip(blue_cfg)
    red_res = generate_chip(red_cfg)

    truth_txt_b = os.path.join(truth_dir, f"obs{obs_id}b.txt")
    truth_txt_r = os.path.join(truth_dir, f"obs{obs_id}r.txt")
    np.savetxt(truth_txt_b, np.column_stack((blue_res.wavelengths, blue_res.truth_1d)), fmt="%.6e %.6e")
    np.savetxt(truth_txt_r, np.column_stack((red_res.wavelengths, red_res.truth_1d)), fmt="%.6e %.6e")

    gal_ap_b = os.path.join(truth_dir, f"obs{obs_id}b_galap_w{GAL_AP_TRUTH_WIDTH_PX:.1f}.txt")
    gal_ap_r = os.path.join(truth_dir, f"obs{obs_id}r_galap_w{GAL_AP_TRUTH_WIDTH_PX:.1f}.txt")
    if blue_res.gal_ap_1d is not None:
        np.savetxt(gal_ap_b, np.column_stack((blue_res.wavelengths, blue_res.gal_ap_1d)), fmt="%.6e %.6e")
    if red_res.gal_ap_1d is not None:
        np.savetxt(gal_ap_r, np.column_stack((red_res.wavelengths, red_res.gal_ap_1d)), fmt="%.6e %.6e")

    gal_spec_b = os.path.join(truth_dir, f"obs{obs_id}b{GAL_SPEC_TRUTH_SUFFIX}")
    gal_spec_r = os.path.join(truth_dir, f"obs{obs_id}r{GAL_SPEC_TRUTH_SUFFIX}")
    sky_spec_b = os.path.join(truth_dir, f"obs{obs_id}b{SKY_SPEC_TRUTH_SUFFIX}")
    sky_spec_r = os.path.join(truth_dir, f"obs{obs_id}r{SKY_SPEC_TRUTH_SUFFIX}")
    if blue_res.gal_spec_1d is not None:
        np.savetxt(
            gal_spec_b,
            np.column_stack((blue_res.wavelengths, blue_res.gal_spec_1d)),
            fmt="%.6e %.6e",
        )
    if red_res.gal_spec_1d is not None:
        np.savetxt(
            gal_spec_r,
            np.column_stack((red_res.wavelengths, red_res.gal_spec_1d)),
            fmt="%.6e %.6e",
        )
    if blue_res.sky_spectrum_counts_1d is not None:
        np.savetxt(
            sky_spec_b,
            np.column_stack((blue_res.wavelengths, blue_res.sky_spectrum_counts_1d)),
            fmt="%.6e %.6e",
        )
    if red_res.sky_spectrum_counts_1d is not None:
        np.savetxt(
            sky_spec_r,
            np.column_stack((red_res.wavelengths, red_res.sky_spectrum_counts_1d)),
            fmt="%.6e %.6e",
        )

    bg_b = os.path.join(truth_dir, f"obs{obs_id}b_bg.fits")
    bg_r = os.path.join(truth_dir, f"obs{obs_id}r_bg.fits")
    if blue_res.bg_truth_2d is not None:
        fits.PrimaryHDU(blue_res.bg_truth_2d).writeto(bg_b, overwrite=True)
    if red_res.bg_truth_2d is not None:
        fits.PrimaryHDU(red_res.bg_truth_2d).writeto(bg_r, overwrite=True)

    for arm, result in (("b", blue_res), ("r", red_res)):
        for kind, component in (("source", result.source_2d), ("host", result.host_2d), ("sky", result.sky_2d)):
            fits.writeto(os.path.join(truth_dir, f"obs{obs_id}{arm}_{kind}.fits"), component, overwrite=False)
    row = {
        "blue_image": os.path.join("spectra", f"obs{obs_id}b.fits"),
        "red_image": os.path.join("spectra", f"obs{obs_id}r.fits"),
        "blue_truth": os.path.join("truth_spectra", f"obs{obs_id}b.txt"),
        "red_truth": os.path.join("truth_spectra", f"obs{obs_id}r.txt"),
        "blue_gal_ap_truth": os.path.join("truth_spectra", f"obs{obs_id}b_galap_w{GAL_AP_TRUTH_WIDTH_PX:.1f}.txt"),
        "red_gal_ap_truth": os.path.join("truth_spectra", f"obs{obs_id}r_galap_w{GAL_AP_TRUTH_WIDTH_PX:.1f}.txt"),
        "blue_galspec_truth": os.path.join("truth_spectra", f"obs{obs_id}b{GAL_SPEC_TRUTH_SUFFIX}"),
        "red_galspec_truth": os.path.join("truth_spectra", f"obs{obs_id}r{GAL_SPEC_TRUTH_SUFFIX}"),
        "blue_skyspec_truth": os.path.join("truth_spectra", f"obs{obs_id}b{SKY_SPEC_TRUTH_SUFFIX}"),
        "red_skyspec_truth": os.path.join("truth_spectra", f"obs{obs_id}r{SKY_SPEC_TRUTH_SUFFIX}"),
        "blue_bg_truth": os.path.join("truth_spectra", f"obs{obs_id}b_bg.fits"),
        "red_bg_truth": os.path.join("truth_spectra", f"obs{obs_id}r_bg.fits"),
        "sn_spectrum": os.path.basename(sn_path),
        "gal_spectrum": os.path.basename(gal_path),
        "sn_scale": float(params["sn_scale"]),
        "total_sn_flux": float(blue_res.total_sn_flux),
        "sky_mode": str(params.get("sky_mode", "tilt")),
        "sky_tilt_span_px": float(params.get("sky_tilt_span_px", 0.5)),
        "blue_wstart": float(params["blue_wstart"]),
        "blue_wend": float(params["blue_wend"]),
        "red_wstart": float(params["red_wstart"]),
        "red_wend": float(params["red_wend"]),
        "blue_sens": os.path.basename(params["blue_sens"]),
        "red_sens": os.path.basename(params["red_sens"]),
        "trace_b_b": trace_blue["trace_b"],
        "trace_b_c": trace_blue["trace_c"],
        "trace_b_d": trace_blue["trace_d"],
        "trace_r_b": trace_red["trace_b"],
        "trace_r_c": trace_red["trace_c"],
        "trace_r_d": trace_red["trace_d"],
        "center_b": blue_res.sn_pos,
        "center_r": red_res.sn_pos,
        "center_y": blue_res.sn_pos,
        "sn_pos": blue_res.sn_pos,
        "gal_pos": blue_res.gal_pos,
        "seeing_arcsec": params["seeing"],
        "gal_width_pix": params["gal_width"] / PIXEL_SCALE,
        "sn_gal_ratio": params["sn_gal_ratio"],
        "sky_ratio": params["sky_ratio"],
        "scenario": blue_res.metadata["scenario"],
        "bg_regime": str(params.get("bg_regime", "")),
    }
    return ObservationPairResult(index=index, blue=blue_res, red=red_res, row=row)
