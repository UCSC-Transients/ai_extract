"""Stage 5 extraction: truth geometry, frozen b_sample, Horne extract with ap_low/ap_high."""
from __future__ import annotations

import numpy as np
from astropy.io import fits

from ai_extract.synthetic.generate import PIXEL_SCALE
from ai_extract.training.bg_sample_constraints import project_bg_sample
from ai_extract.training.stage4_extraction import (
    extract_spectrum_arm,
    resolve_mixed_id_path,
    trace_params_to_apall_dict,
)
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.training.deploy_geometry import DeployGeometry
from ai_extract.training.truth_geometry import TruthGeometry
from ai_extract.utils.aperture_extraction import EXTRACTION_HORNE


def seeing_pix_from_row(row) -> float:
    seeing_arcsec = float(row.get("seeing_arcsec", 2.0) if hasattr(row, "get") else 2.0)
    return max(seeing_arcsec / PIXEL_SCALE, 0.5)


def trace_params_to_apall_stage5(
    tp: TraceFinderParams,
    *,
    center_px: float,
    ap_low_px: float,
    ap_high_px: float,
    b_sample: list[float],
    nx: int,
    legendre_bcd: tuple[float, float, float] | None = None,
    seeing_fwhm_pix: float | None = None,
    extraction_method: str = EXTRACTION_HORNE,
) -> dict:
    width_px = float(ap_low_px) + float(ap_high_px)
    d = trace_params_to_apall_dict(
        tp,
        center_px=center_px,
        width_px=width_px,
        b_sample=project_bg_sample(
            width_px,
            b_sample,
            ap_low_px=float(ap_low_px),
            ap_high_px=float(ap_high_px),
        ),
        nx=nx,
        legendre_bcd=legendre_bcd,
    )
    d["ap_low"] = float(ap_low_px)
    d["ap_high"] = float(ap_high_px)
    d["extraction_method"] = extraction_method
    d["var_floor"] = 1.0
    if seeing_fwhm_pix is not None:
        d["seeing_fwhm_pix"] = float(seeing_fwhm_pix)
    return d


def extract_spectrum_pair_stage5(
    root_dir: str,
    row,
    *,
    geom: DeployGeometry | TruthGeometry,
    ap_low_px: float,
    ap_high_px: float,
    b_sample: list[float],
    seeing_fwhm_pix: float | None = None,
    extraction_method: str = EXTRACTION_HORNE,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blue/red flux + err with asymmetric aperture and Horne extraction."""
    seeing = seeing_fwhm_pix if seeing_fwhm_pix is not None else seeing_pix_from_row(row)
    blue_fits = resolve_mixed_id_path(root_dir, str(row["blue_image"]))
    nx = int(fits.getdata(blue_fits).shape[1])
    leg_b = getattr(geom, "legendre_blue", None)
    leg_r = getattr(geom, "legendre_red", None)
    pb = trace_params_to_apall_stage5(
        geom.tp_blue,
        center_px=float(geom.center_blue),
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
        b_sample=b_sample,
        nx=nx,
        legendre_bcd=leg_b,
        seeing_fwhm_pix=seeing,
        extraction_method=extraction_method,
    )
    pr = trace_params_to_apall_stage5(
        geom.tp_red,
        center_px=float(geom.center_red),
        ap_low_px=ap_low_px,
        ap_high_px=ap_high_px,
        b_sample=b_sample,
        nx=nx,
        legendre_bcd=leg_r,
        seeing_fwhm_pix=seeing,
        extraction_method=extraction_method,
    )
    b_spec, b_err = extract_spectrum_arm(root_dir, row["blue_image"], pb, verbose=verbose)
    r_spec, r_err = extract_spectrum_arm(root_dir, row["red_image"], pr, verbose=verbose)
    return (
        np.asarray(b_spec, dtype=np.float64).ravel(),
        np.asarray(b_err, dtype=np.float64).ravel(),
        np.asarray(r_spec, dtype=np.float64).ravel(),
        np.asarray(r_err, dtype=np.float64).ravel(),
    )
