"""Stage 4: frozen Stage 3 center+trace, fixed aperture + variable b_sample → apall spectra."""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ai_extract.models.spectrum_extraction_vit import SpectrumExtractionViT
from ai_extract.models.trace_param_vit import TraceParamViT, load_trace_checkpoint_file
from ai_extract.training.deploy_geometry import DeployGeometry
from ai_extract.training.stage1_trainer import load_state_dict_compatible, prepare_inputs
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.utils.apall_wrapper import run_apall

STAGE4_FIXED_WIDTH_PX_DEFAULT = 6.0
# IRAF ``b_order``: number of Legendre terms (2 = linear along spatial axis).
STAGE4_BG_ORDER = 2
# Match ``kptapall.par`` / apall defaults for background ICFIT.
STAGE4_BG_NAVERAGE = -99
STAGE4_BG_NITERATE = 3
STAGE4_BG_LOW_REJECT = 2.0
STAGE4_BG_HIGH_REJECT = 2.0
STAGE4_BG_GROW = 1.0


def resolve_mixed_id_path(root_dir: str, rel_path: str) -> str:
    full = os.path.join(root_dir, rel_path)
    if os.path.exists(full):
        return full
    rel_norm = os.path.normpath(rel_path)
    legacy_token = f"spectra{os.sep}truth_spectra{os.sep}"
    if legacy_token in rel_norm:
        rel_alt = rel_norm.replace(legacy_token, f"truth_spectra{os.sep}")
        alt_full = os.path.join(root_dir, rel_alt)
        if os.path.exists(alt_full):
            return alt_full
    dir_part = os.path.dirname(rel_norm)
    base = os.path.basename(rel_norm)
    m = re.match(r"^(obs)(\d+)([br])(\.[^/]+)$", base, flags=re.IGNORECASE)
    if not m:
        raise FileNotFoundError(full)
    prefix, digits, arm, ext = m.groups()
    digits_int = int(digits)
    for cand_digits in [str(digits_int), f"{digits_int:03d}", f"{digits_int:04d}"]:
        cand_rel = os.path.join(dir_part, f"{prefix}{cand_digits}{arm}{ext}") if dir_part else (
            f"{prefix}{cand_digits}{arm}{ext}"
        )
        cand_full = os.path.join(root_dir, cand_rel)
        if os.path.exists(cand_full):
            return cand_full
    raise FileNotFoundError(full)


def load_truth_spectra(root_dir: str, row) -> tuple[np.ndarray, np.ndarray]:
    """Load independent input target detector-total spectra, not aperture estimates."""
    b_path = resolve_mixed_id_path(root_dir, str(row["blue_truth"]))
    r_path = resolve_mixed_id_path(root_dir, str(row["red_truth"]))
    b = np.loadtxt(b_path)[:, 1].astype(np.float32)
    r = np.loadtxt(r_path)[:, 1].astype(np.float32)
    return b, r


def load_arm_fits_2d(
    root_dir: str,
    row,
    arm: str,
    *,
    column_skysub: bool = False,
) -> np.ndarray:
    """
    Load science arm from FITS (``blue_image`` / ``red_image``).

    Extraction and background metrics use ``column_skysub=False`` (original counts).
    ViT inputs use column-skysub channel 0/4 from the dataset stack instead.
    """
    from astropy.io import fits

    from ai_extract.utils.flat_profile import column_sky_subtract

    col = "blue_image" if arm == "blue" else "red_image"
    path = resolve_mixed_id_path(root_dir, str(row[col]))
    img = np.asarray(fits.getdata(path), dtype=np.float64)
    if column_skysub:
        return column_sky_subtract(img)
    return img


def project_bg_sample(width_px: float, b: list[float]) -> list[float]:
    from ai_extract.training.bg_sample_constraints import project_bg_sample as _project

    return _project(width_px, b)


def trace_params_to_apall_dict(
    tp: TraceFinderParams,
    *,
    center_px: float,
    width_px: float,
    b_sample: list[float],
    nx: int,
    legendre_bcd: tuple[float, float, float] | None = None,
) -> dict:
    d = tp.to_json_dict()
    d["center"] = float(center_px)
    d["width"] = float(width_px)
    d["b_sample"] = [float(x) for x in b_sample]
    d["b_order"] = int(STAGE4_BG_ORDER)
    d["b_naverage"] = int(STAGE4_BG_NAVERAGE)
    d["b_niterate"] = int(STAGE4_BG_NITERATE)
    d["b_low_reject"] = float(STAGE4_BG_LOW_REJECT)
    d["b_high_reject"] = float(STAGE4_BG_HIGH_REJECT)
    d["b_grow"] = float(STAGE4_BG_GROW)
    d["t_sample"] = f"0:{int(nx)}"
    d["line"] = int(nx // 2)
    if legendre_bcd is not None:
        d["trace_b"] = float(legendre_bcd[0])
        d["trace_c"] = float(legendre_bcd[1])
        d["trace_d"] = float(legendre_bcd[2])
    return d


@dataclass
class FrozenStage3Deploy:
    center_model: SpectrumExtractionViT
    trace_model: TraceParamViT
    device: torch.device

    @torch.no_grad()
    def geometry_batch(
        self,
        blue_img: torch.Tensor,
        red_img: torch.Tensor,
        *,
        batch_normalize: bool = False,
    ) -> DeployGeometry:
        """Per-arm centers from Stage 1/3 center heads; per-arm trace from Stage 3 trace model."""
        inputs = prepare_inputs(blue_img, red_img, batch_normalize).to(self.device)
        c_out = self.center_model(inputs)
        center_blue = float(c_out.center_blue[0].item())
        center_red = float(c_out.center_red[0].item())
        tout = self.trace_model(inputs)
        pb, pr = self.trace_model.decode_params_batch(tout)
        return DeployGeometry(
            center_blue=center_blue,
            center_red=center_red,
            tp_blue=pb[0],
            tp_red=pr[0],
        )


def load_frozen_stage3(
    *,
    center_ckpt: str | Path,
    trace_ckpt: str | Path,
    device: torch.device,
    y_min: float = 60.0,
    y_max: float = 100.0,
) -> FrozenStage3Deploy:
    center_model = SpectrumExtractionViT(y_min=y_min, y_max=y_max).to(device)
    trace_model = TraceParamViT().to(device)
    load_state_dict_compatible(center_model, str(center_ckpt), device)
    load_trace_checkpoint_file(trace_model, trace_ckpt, device)
    center_model.eval()
    trace_model.eval()
    return FrozenStage3Deploy(center_model=center_model, trace_model=trace_model, device=device)


def extract_spectrum_arm(
    root_dir: str,
    rel_image: str,
    params: dict,
    *,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    fits_path = resolve_mixed_id_path(root_dir, rel_image)
    out_txt = tempfile.NamedTemporaryFile(delete=False, suffix=".txt").name
    try:
        from astropy.io import fits
        with fits.open(fits_path) as hdus:
            variance = hdus["VARIANCE"].data.copy() if "VARIANCE" in hdus else None
            mask = hdus["MASK"].data.astype(bool) if "MASK" in hdus else None
        spec, err, _ = run_apall(fits_path, params, out_txt, plot=False, verbose=verbose,
                                 variance=variance, bad_mask=mask)
        return np.asarray(spec, dtype=np.float64).ravel(), np.asarray(err, dtype=np.float64).ravel()
    finally:
        try:
            os.remove(out_txt)
        except OSError:
            pass


def extract_spectrum_pair(
    root_dir: str,
    row,
    *,
    geom: DeployGeometry | None = None,
    center_blue_px: float | None = None,
    center_red_px: float | None = None,
    tp_blue: TraceFinderParams | None = None,
    tp_red: TraceFinderParams | None = None,
    center_px: float | None = None,
    width_px: float,
    b_sample: list[float],
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blue/red flux + err arrays using per-arm center and trace."""
    from astropy.io import fits

    if geom is not None:
        center_blue_px = geom.center_blue
        center_red_px = geom.center_red
        tp_blue = geom.tp_blue
        tp_red = geom.tp_red
    if center_blue_px is None or center_red_px is None or tp_blue is None or tp_red is None:
        if center_px is None:
            raise ValueError("provide geom or both center_blue_px/center_red_px and trace params")
        center_blue_px = float(center_px)
        center_red_px = float(center_px)
        tp_blue = tp_blue or TraceFinderParams()
        tp_red = tp_red or TraceFinderParams()

    blue_fits = resolve_mixed_id_path(root_dir, str(row["blue_image"]))
    nx = int(fits.getdata(blue_fits).shape[1])
    b_proj = project_bg_sample(width_px, b_sample)
    leg_b = getattr(geom, "legendre_blue", None) if geom is not None else None
    leg_r = getattr(geom, "legendre_red", None) if geom is not None else None
    pb = trace_params_to_apall_dict(
        tp_blue,
        center_px=float(center_blue_px),
        width_px=width_px,
        b_sample=b_proj,
        nx=nx,
        legendre_bcd=leg_b,
    )
    pr = trace_params_to_apall_dict(
        tp_red,
        center_px=float(center_red_px),
        width_px=width_px,
        b_sample=b_proj,
        nx=nx,
        legendre_bcd=leg_r,
    )
    # This helper serves oracle synthetic diagnostics; seeing is explicitly label-derived.
    from ai_extract.synthetic.generate import PIXEL_SCALE
    for params in (pb,pr):
        params["extraction_method"] = "horne"
        params["seeing_fwhm_pix"] = float(row["seeing_arcsec"])/PIXEL_SCALE
    b_spec, b_err = extract_spectrum_arm(root_dir, row["blue_image"], pb, verbose=verbose)
    r_spec, r_err = extract_spectrum_arm(root_dir, row["red_image"], pr, verbose=verbose)
    return b_spec, b_err, r_spec, r_err
