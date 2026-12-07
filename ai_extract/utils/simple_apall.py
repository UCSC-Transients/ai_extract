__all__ = ['run_apall', 'read_par_file']

import argparse
from astropy.io import fits
import numpy as np
import re
import os
import csv
import matplotlib.pyplot as plt
from astropy.visualization import ZScaleInterval, LinearStretch, ImageNormalize
# TensorBoard image logging imports
from scipy.optimize import curve_fit


from ai_extract.utils.center1d import center1d
from ai_extract.extraction import aperture_coverage
from ai_extract.utils.aperture_extraction import (
    apply_aperture_validity,
    aperture_validity_mask,
    build_extraction_profile,
    extract_spectrum_from_profile,
    resolve_aperture_params,
)


def gaussian(x, a, mu, sigma, c):
    return a * np.exp(-(x - mu)**2 / (2 * sigma**2)) + c


def read_par_file(filename):
    def parse_bool(val):
        val_l = val.strip().lower()
        if val_l in ('yes', 'true', '1'):
            return True
        elif val_l in ('no', 'false', '0'):
            return False
        else:
            raise ValueError(f"Cannot parse boolean: {val}")
    par_dict = {}
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        for parts in reader:
            if not parts or parts[0].strip().startswith('#'):
                continue
            if len(parts) >= 4:
                key = parts[0].strip()
                typ = parts[1].strip()
                val = parts[3].strip()
                # Type casting
                if typ == 's':
                    # preserve quoted strings
                    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                        val_cast = val[1:-1]
                    else:
                        val_cast = val
                elif typ == 'b':
                    val_cast = parse_bool(val)
                elif typ == 'i':
                    if float(val).is_integer():
                        val_cast = int(float(val))
                    else:
                        raise ValueError(f"Invalid integer value: {val}")
                elif typ == 'r':
                    val_cast = float(val)
                else:
                    val_cast = val
                par_dict[key] = val_cast
    return par_dict

def _parabola_vertex_y(y_pts: np.ndarray, flux_pts: np.ndarray) -> float | None:
    """Sub-pixel peak from a quadratic; None if not a maximum."""
    if y_pts.size < 3:
        return None
    coeffs = np.polyfit(y_pts, flux_pts, 2)
    a = float(coeffs[0])
    if abs(a) < 1e-12 or a >= 0:
        return None
    return float(-coeffs[1] / (2.0 * a))


def find_peak_near(profile, expected_pos, search_width, method='parabola'):

    ny = len(profile)
    y = np.arange(ny, dtype=np.float64)
    min_y = max(0, int(np.floor(expected_pos - search_width)))
    max_y = min(ny, int(np.ceil(expected_pos + search_width)) + 1)
    y_sub = y[min_y:max_y]
    p_sub = np.asarray(profile[min_y:max_y], dtype=np.float64)

    if len(p_sub) < 3:
        return None, None

    try:
        if method == 'parabola':
            peak_pos = _parabola_vertex_y(y_sub, p_sub)
            if peak_pos is not None and min_y <= peak_pos <= (max_y - 1):
                fit_vals = np.polyval(np.polyfit(y_sub, p_sub, 2), y_sub)
                sn_ratio = float(np.max(fit_vals) / (np.std(p_sub - fit_vals) + 1e-6))
                return peak_pos, sn_ratio

            # Bright ridge: parabola on the full window can open upward; use local argmax.
            imax = int(np.argmax(p_sub))
            y_peak = float(y_sub[imax])
            if 0 < imax < len(p_sub) - 1:
                peak_pos = _parabola_vertex_y(y_sub[imax - 1 : imax + 2], p_sub[imax - 1 : imax + 2])
                if peak_pos is not None:
                    y_peak = peak_pos
            sn_ratio = float(p_sub[imax] / (np.std(p_sub) + 1e-6))
            return y_peak, sn_ratio
        else:
            p0 = [p_sub.max() - p_sub.min(), expected_pos, search_width / 2, p_sub.min()]
            popt, _ = curve_fit(gaussian, y_sub, p_sub, p0=p0)
            peak_pos = popt[1]
            if min_y <= peak_pos <= (max_y - 1):
                return peak_pos, popt[0] / (np.std(p_sub) + 1e-6)
    except Exception:
        return None, None

    return None, None


def _trace_spatial_window(ny: int, center_y: float, cwidth: float) -> tuple[int, int]:
    """
    IRAF ``ap_ctrace`` scrolling buffer: ``nlines = 5 * t_width`` (see aptrace.x).

    Column sums use only this y-range around the current trace, not the full chip.
    """
    nlines = max(5, int(5.0 * float(cwidth)))
    line1 = max(0, int(center_y + 0.5 - nlines // 2))
    line2 = min(ny, line1 + nlines)
    line1 = max(0, line2 - nlines)
    return line1, line2


def _sum_profile(
    image: np.ndarray,
    x: int,
    t_nsum: int,
    t_sample,
    *,
    center_y: float,
    cwidth: float,
) -> tuple[np.ndarray, int]:
    """Sum ``t_nsum`` dispersion columns into a 1D spatial profile (IRAF local window)."""
    ny, _nx = image.shape
    x_start = max(int(t_sample[0]), x - t_nsum // 2)
    x_end = min(int(t_sample[1]), x + t_nsum // 2 + 1)
    line1, line2 = _trace_spatial_window(ny, center_y, cwidth)
    prof = image[line1:line2, x_start:x_end].sum(axis=1).astype(np.float64)
    return prof, line1


def _walk_trace_direction(
    image: np.ndarray,
    *,
    x_start: int,
    x_step: int,
    x_stop,
    t_nsum: int,
    t_sample,
    t_nlost: int,
    t_width: float,
    radius: float,
    threshold: float,
    seed_y: float,
    center_anchor: float,
    max_sample_jump_px: float,
    max_drift_from_center_px: float,
    x_vals: list,
    y_vals: list,
    verbose: bool,
    direction: str,
) -> None:
    """Step along dispersion; keep seed on failed groups, advance seed on success."""
    lost_count = 0
    x = x_start
    seed = float(seed_y)
    while (x_step < 0 and x >= x_stop and x >= int(t_sample[0])) or (
        x_step > 0 and x < x_stop and x <= int(t_sample[1])
    ):
        if lost_count >= t_nlost:
            break
        profile, line0 = _sum_profile(
            image, x, t_nsum, t_sample, center_y=seed, cwidth=t_width
        )
        peak, peak_sn = center1d(
            seed - line0,
            profile,
            t_width,
            radius=radius,
            threshold=threshold,
        )
        peak = None if peak is None else float(peak) + line0
        reject = None
        if peak is not None and abs(float(peak) - seed) > max_sample_jump_px:
            reject = "jump"
        elif peak is not None and abs(float(peak) - center_anchor) > max_drift_from_center_px:
            reject = "drift"
        if reject is not None:
            lost_count += 1
            if verbose:
                print(
                    f"{direction} x={x} {reject.upper()} peak={peak:.3f} seed={seed:.3f} "
                    f"anchor={center_anchor:.3f} ({lost_count}/{t_nlost})"
                )
        elif peak is not None:
            x_vals.append(x)
            y_vals.append(float(peak))
            seed = float(peak)
            lost_count = 0
            if verbose:
                print(f"{direction} x={x} peak={peak:.3f} sn={peak_sn}")
        else:
            lost_count += 1
            if verbose:
                print(f"{direction} x={x} LOST seed={seed:.3f} ({lost_count}/{t_nlost})")
        x += x_step


def find_trace(
    image,
    center_guess,
    start_x=None,
    t_nsum=50,
    t_step=20,
    t_nlost=9,
    t_order=3,
    t_regions=None,
    t_niterate=3,
    t_low_reject=3.0,
    t_high_reject=3.0,
    *,
    t_width=5.0,
    radius=10.0,
    threshold=0.0,
    params=None,
    plot=False,
    axs=None,
    verbose=True,
    max_sample_jump_px=5.0,
    max_drift_from_center_px=10.0,
):
    """
    Trace finder modeled on IRAF ``aptrace`` / ``ap_ctrace`` (NOAO apextract).

    See: https://github.com/iraf-community/iraf/blob/main/noao/twodspec/apextract/aptrace.x

    Uses ``center1d`` (``t_width``, ``radius``, ``threshold``), scrolling ``5*t_width`` column
    sums, ``t_nlost`` walk, and Legendre fit with sigma rejection.

    Jump/drift limits act as automatic sample-region bounds (reject samples that leave the
    trusted SN anchor or jump too far from the previous column).
    """
    ny, nx = image.shape
    x_vals = []
    y_vals = []

    # Ensure axs is initialized when plot=True but axs is None
    if plot and axs is None:
        fig, axs_array = plt.subplots(4, 1, figsize=(12, 8))
        axs = list(axs_array)

    if t_regions is None:
        t_sample = [0, nx]
    else:
        t_sample = np.array(t_regions)[0]

    if start_x is None:
        center_x = int(round(nx // 2))
    else:
        center_x = start_x
    center_y = center_guess
    cwidth = float(t_width)

    # Initial peak at dispersion center: seed only from center_guess.
    profile, line0 = _sum_profile(
        image, center_x, t_nsum, t_sample, center_y=center_y, cwidth=cwidth
    )
    peak, peak_sn = center1d(
        center_y - line0,
        profile,
        cwidth,
        radius=float(radius),
        threshold=float(threshold),
    )
    peak = None if peak is None else float(peak) + line0
    if verbose:
        print("CENTER: ", center_guess, "PEAK: ", peak)
    first_center_y: float | None = None
    if peak is not None:
        x_vals.append(center_x)
        y_vals.append(float(peak))
        first_center_y = float(peak)

    # Both directions seed from the first center peak when found, else center_guess.
    track_seed = first_center_y if first_center_y is not None else float(center_y)

    _walk_trace_direction(
        image,
        x_start=center_x - t_step,
        x_step=-t_step,
        x_stop=0,
        t_nsum=t_nsum,
        t_sample=t_sample,
        t_nlost=t_nlost,
        t_width=cwidth,
        radius=float(radius),
        threshold=float(threshold),
        seed_y=track_seed,
        center_anchor=float(center_y),
        max_sample_jump_px=float(max_sample_jump_px),
        max_drift_from_center_px=float(max_drift_from_center_px),
        x_vals=x_vals,
        y_vals=y_vals,
        verbose=verbose,
        direction="LEFT",
    )
    _walk_trace_direction(
        image,
        x_start=center_x + t_step,
        x_step=t_step,
        x_stop=nx,
        t_nsum=t_nsum,
        t_sample=t_sample,
        t_nlost=t_nlost,
        t_width=cwidth,
        radius=float(radius),
        threshold=float(threshold),
        seed_y=track_seed,
        center_anchor=float(center_y),
        max_sample_jump_px=float(max_sample_jump_px),
        max_drift_from_center_px=float(max_drift_from_center_px),
        x_vals=x_vals,
        y_vals=y_vals,
        verbose=verbose,
        direction="RIGHT",
    )

    # Sort by x
    x_vals = np.array(x_vals)
    y_vals = np.array(y_vals)
    sort_idx = np.argsort(x_vals)
    x_vals = x_vals[sort_idx]
    y_vals = y_vals[sort_idx]
    mask_range = (t_sample[0] <= x_vals) & (x_vals <= t_sample[1])
    y_vals = y_vals[mask_range]
    x_vals = x_vals[mask_range]
    if len(x_vals) == 0 or len(y_vals) == 0:
        return None, None, None, None

    if verbose:
        print(x_vals.min(), x_vals.max())
    # Iterative sigma clipping
    mask = np.ones_like(y_vals, dtype=bool)
    if t_niterate > 0 and len(x_vals) > 0:
        for _ in range(t_niterate):
            if np.sum(mask) < 2:
                break
            try:
                coeff = np.polynomial.legendre.legfit(x_vals[mask], y_vals[mask], t_order)
            except np.linalg.LinAlgError:
                if verbose:
                    print("Legendre fit failed: skipping this sample.")
                return None, None, None, None
            fit_vals = np.polynomial.legendre.legval(x_vals, coeff)
            residuals = y_vals - fit_vals
            rms = np.sqrt(np.mean(residuals**2))
            mask_new = (residuals >= -1*t_low_reject*rms) & (residuals <= t_high_reject*rms)
            if np.all(mask_new == mask):
                break
            mask &= mask_new

    # Fit Legendre polynomial
    if len(x_vals) >= t_order + 1:
        leg_coeff = np.polynomial.legendre.legfit(x_vals[mask], y_vals[mask], t_order)
    else:
        leg_coeff = None
    
    if plot == True:

        import io

        if len(x_vals) > 1 and leg_coeff is not None:
            # Top:  trace plot
            axs[0].plot(x_vals, y_vals, marker='+', linestyle='None', color='black', label='Trace Points')
            axs[0].plot(x_vals[~mask], y_vals[~mask], marker='D', linestyle='None', color='red', label='Outlier Points')
            print("LEG: ", leg_coeff)
            if leg_coeff is not None:
                fit_trace = np.polynomial.legendre.legval(np.arange(nx), leg_coeff)
                axs[0].plot(np.arange(nx), fit_trace, '-', color='blue', label='Trace Fit')
            axs[0].set_xlabel('X pixel')
            axs[0].set_ylabel('Y pixel')

            # Middle: Blue image with aperture and background bounds
            if leg_coeff is not None:
                zscale = ZScaleInterval()
                norm = ImageNormalize(image, interval=zscale, stretch=LinearStretch())

                axs[1].imshow(image, origin='lower', cmap='gray', norm=norm, aspect='auto')

                ap_l, ap_h, _ = resolve_aperture_params(params)
                ap_lower = fit_trace - ap_l
                ap_upper = fit_trace + ap_h
                axs[1].plot(np.arange(nx), ap_lower, color='blue', linestyle='-')
                axs[1].plot(np.arange(nx), ap_upper, color='blue', linestyle='-')

                b_regions = []
                b_sample_str = str(params["b_sample"]).strip().strip('"').strip("'")
                for part in b_sample_str.split(','):
                    part = part.strip()
                    bounds = part.split(':')
                    if len(bounds) == 2:
                        try:
                            start = float(bounds[0].strip())
                            end = float(bounds[1].strip())
                            if start > end:
                                start, end = end, start
                            lower = fit_trace + start
                            upper = fit_trace + end
                            axs[1].plot(np.arange(nx), lower, color='red', linestyle='--')
                            axs[1].plot(np.arange(nx), upper, color='red', linestyle='--')
                            #b_regions.append((start, end))
                        except:
                            pass

    return leg_coeff, x_vals, y_vals, mask if t_niterate > 0 else np.ones_like(y_vals, dtype=bool)

def _parse_b_sample_regions(b_sample) -> list[tuple[float, float]]:
    """IRAF-style ``b_sample``: four offsets ``[b0,b1,b2,b3]`` or ``\"b0:b1,b2:b3\"`` string."""
    if b_sample is None:
        return []
    if isinstance(b_sample, (list, tuple)) and len(b_sample) == 4:
        b = [float(x) for x in b_sample]
        return [(b[0], b[1]), (b[2], b[3])]
    b_regions: list[tuple[float, float]] = []
    b_sample_str = str(b_sample).strip().strip('"').strip("'")
    for part in b_sample_str.split(","):
        part = part.strip()
        bounds = part.split(":")
        if len(bounds) == 2:
            try:
                start = float(bounds[0].strip())
                end = float(bounds[1].strip())
                if start > end:
                    start, end = end, start
                b_regions.append((start, end))
            except ValueError:
                pass
    return b_regions


def _pixel_overlap_weights(ny: int, lo: float, hi: float) -> np.ndarray:
    """
    Fractional overlap of interval ``[lo, hi]`` with pixel bins.

    Pixel ``i`` spans ``[i-0.5, i+0.5]``.
    """
    lo_i, hi_i = sorted((float(lo), float(hi)))
    lo_c = max(lo_i, -0.5)
    hi_c = min(hi_i, float(ny) - 0.5)
    if hi_c <= lo_c:
        return np.zeros(int(ny), dtype=np.float64)
    rows = np.arange(int(ny), dtype=np.float64)
    pix_lo = rows - 0.5
    pix_hi = rows + 0.5
    return np.maximum(0.0, np.minimum(pix_hi, hi_c) - np.maximum(pix_lo, lo_c))


def _b_sample_to_icfit_string(b_sample) -> str:
    """IRAF ``b_sample`` as ICFIT ``sample`` string (offsets relative to trace center)."""
    regions = _parse_b_sample_regions(b_sample)
    if not regions:
        return "*"
    return ",".join(f"{a}:{b}" for a, b in regions)


def _rg_xrange_indices(x_sorted: np.ndarray, lo: float, hi: float) -> tuple[int, int] | None:
    """Indices into ``x_sorted`` for values in ``[lo, hi]`` (IRAF ``rg_xadd``)."""
    if x_sorted.size == 0:
        return None
    a1, b1 = (min(lo, hi), max(lo, hi))
    a2, b2 = float(x_sorted[0]), float(x_sorted[-1])
    if b1 < a2 or a1 > b2:
        return None
    a1 = max(a2, min(b2, a1))
    b1 = max(a2, min(b2, b1))
    if x_sorted[0] <= x_sorted[-1]:
        k = int(np.searchsorted(x_sorted, a1, side="left"))
        j = int(np.searchsorted(x_sorted, b1, side="right")) - 1
    else:
        k = int(np.searchsorted(-x_sorted, -b1, side="left"))
        j = int(np.searchsorted(-x_sorted, -a1, side="right")) - 1
    if k > j:
        return None
    return k, j


def _rg_parse_sample_ranges(sample: str, x_sorted: np.ndarray) -> list[tuple[int, int]]:
    """Parse ICFIT sample string into inclusive index ranges (``rg_xranges``)."""
    ranges: list[tuple[int, int]] = []
    text = str(sample).strip()
    if not text or text == "*":
        return [(0, int(x_sorted.size) - 1)]
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if part == "*":
            return [(0, int(x_sorted.size) - 1)]
        if ":" in part:
            a_s, b_s = part.split(":", 1)
            lo, hi = float(a_s), float(b_s)
        else:
            lo = hi = float(part)
        idx = _rg_xrange_indices(x_sorted, lo, hi)
        if idx is not None:
            ranges.append(idx)
    return ranges


def _rg_wtbin(
    ranges: list[tuple[int, int]],
    nbin: int,
    x: np.ndarray,
    w: np.ndarray,
    y: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    IRAF ``rg_wtbin`` — average (``nbin > 0``) or median (``nbin < 0``) within sample ranges.

    When ``y`` is None only ``x`` and ``w`` are binned (ICFIT setup); otherwise ``y`` is binned
    with the same bin boundaries using the signed ``nbin``.
    """
    npts = max(1, abs(int(nbin)))
    use_median = int(nbin) < 0
    x_out: list[float] = []
    w_out: list[float] = []
    y_out: list[float] = [] if y is not None else None

    if abs(int(nbin)) < 2:
        for k, j in ranges:
            for i in range(k, j + 1):
                x_out.append(float(x[i]))
                w_out.append(float(w[i]))
                if y_out is not None:
                    y_out.append(float(y[i]))
        xo = np.asarray(x_out, dtype=np.float64)
        wo = np.asarray(w_out, dtype=np.float64)
        yo = np.asarray(y_out, dtype=np.float64) if y_out is not None else None
        return xo, wo, yo

    min_tail = max(min(npts, 3), (npts + 1) // 2)

    for k, j in ranges:
        nsample = 0
        i = k
        while i <= j:
            n = max(0, min(npts, j - i + 1))
            if nsample > 0 and n < min_tail:
                break
            nsample += 1
            wseg = w[i : i + n]
            wt = float(np.sum(wseg))
            if y_out is not None:
                seg = y[i : i + n]
                if use_median:
                    val = float(np.median(seg))
                elif wt != 0.0:
                    val = float(np.sum(seg * wseg) / wt)
                else:
                    val = float(np.mean(seg))
                y_out.append(val)
            xseg = x[i : i + n]
            if use_median:
                x_out.append(float(np.median(xseg)))
            elif wt != 0.0:
                x_out.append(float(np.sum(xseg * wseg) / wt))
            else:
                x_out.append(float(np.mean(xseg)))
            w_out.append(wt)
            i += n

    xo = np.asarray(x_out, dtype=np.float64)
    wo = np.asarray(w_out, dtype=np.float64)
    yo = np.asarray(y_out, dtype=np.float64) if y_out is not None else None
    return xo, wo, yo


def _interp_linear_row(profile: np.ndarray, row: float) -> float:
    """Linear interpolation along spatial axis (IRAF ``asieval`` on a column)."""
    ny = profile.size
    if row <= 0.0:
        return float(profile[0])
    if row >= ny - 1:
        return float(profile[-1])
    i0 = int(np.floor(row))
    frac = row - i0
    return float((1.0 - frac) * profile[i0] + frac * profile[i0 + 1])


def _apall_sky_profile_at_column(
    profile: np.ndarray,
    center_y: float,
    rel_limits: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolated sky samples along spatial axis for one dispersion column.

    Matches ``ap_skyeval`` ``B_FIT``: linear interpolator, samples on pixel grid
    relative to trace center (``x`` offsets).
    """
    ny = profile.size
    if not rel_limits:
        rel_lo, rel_hi = -float(ny), float(ny)
    else:
        rel_lo = min(min(a, b) for a, b in rel_limits)
        rel_hi = max(max(a, b) for a, b in rel_limits)
    xmin = center_y + rel_lo
    xmax = center_y + rel_hi
    ix1 = max(0, int(np.floor(xmin)) - 1)
    ix2 = min(ny - 1, int(np.ceil(xmax)) + 1)
    nfit = ix2 - ix1 + 1
    if nfit < 3:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    c = float(center_y)
    a = float(ix1) + c - int(c)
    x_rel: list[float] = []
    y_vals: list[float] = []
    for _ in range(nfit - 1):
        x_rel.append(round(1000.0 * (a - c)) / 1000.0)
        y_vals.append(_interp_linear_row(profile, a))
        a += 1.0
    return np.asarray(x_rel, dtype=np.float64), np.asarray(y_vals, dtype=np.float64)


def _icfit_reject_legendre(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    coeff: np.ndarray,
    *,
    low_reject: float,
    high_reject: float,
    grow: float,
    niterate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """IRAF ``ic_reject`` on composite fitting points."""
    w = np.asarray(w, dtype=np.float64).copy()
    if niterate <= 0 or (low_reject <= 0 and high_reject <= 0):
        return w, coeff

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rej = np.zeros(x.size, dtype=bool)
    coeff = np.asarray(coeff, dtype=np.float64)

    for _ in range(niterate):
        fit_y = np.polynomial.legendre.legval(x, coeff)
        resid = y - fit_y
        active = (~rej) & (w > 0)
        if int(np.sum(active)) < 5:
            break
        sigma = float(np.sqrt(np.mean(resid[active] ** 2)))
        if sigma <= 0:
            break
        low_cut = -low_reject * sigma if low_reject > 0 else -np.inf
        high_cut = high_reject * sigma if high_reject > 0 else np.inf

        pixgrow = 0.0
        if grow > 0 and x.size > 1:
            steps = np.abs(np.diff(x))
            steps = steps[steps > 1e-4]
            if steps.size:
                pixgrow = max(grow / float(np.min(steps)), grow / float(np.max(steps)))

        new_rej = np.zeros_like(rej)
        for i in range(x.size):
            if rej[i] or w[i] <= 0:
                continue
            if low_cut < resid[i] < high_cut:
                continue
            i_min = max(0, int(i - pixgrow))
            i_max = min(x.size - 1, int(i + pixgrow))
            for j in range(i_min, i_max + 1):
                if abs(x[i] - x[j]) <= grow and w[j] > 0 and not rej[j]:
                    new_rej[j] = True

        if not np.any(new_rej):
            break
        rej |= new_rej
        w[rej] = 0.0
        active = w > 0
        if int(np.sum(active)) < 1:
            break
        deg = min(coeff.size - 1, int(np.sum(active)) - 1)
        if deg < 0:
            break
        coeff = np.polynomial.legendre.legfit(x[active], y[active], deg, w=w[active])

    return w, coeff


def fit_background_legendre_coeffs(
    profile: np.ndarray,
    center_y: float,
    params: dict,
) -> np.ndarray | None:
    """
    Legendre coefficients for apall ``background=fit`` at one column.

    Evaluates as ``b(y) = legval(y - center_y, coeff)`` with ``y`` in pixel row coords.
    """
    regions = _parse_b_sample_regions(params.get("b_sample"))
    if not regions:
        return None
    ap_l, ap_h, _ = resolve_aperture_params(params)
    ap_rel = (-float(ap_l), float(ap_h))
    rel_limits = list(regions) + [ap_rel]
    x_pts, y_pts = _apall_sky_profile_at_column(profile, center_y, rel_limits)
    # Masked detector samples (including their interpolation neighbours) must
    # not poison a whole median bin or Legendre fit with NaNs.
    finite = np.isfinite(x_pts) & np.isfinite(y_pts)
    x_pts, y_pts = x_pts[finite], y_pts[finite]
    if x_pts.size < 2:
        return None

    order = np.argsort(x_pts)
    x_pts = x_pts[order]
    y_pts = y_pts[order]
    w_pts = np.ones_like(x_pts)

    sample = _b_sample_to_icfit_string(params.get("b_sample"))
    ranges = _rg_parse_sample_ranges(sample, x_pts)
    if not ranges:
        return None

    b_naverage = int(params.get("b_naverage", -99))
    # A median flux belongs at the median sample coordinate, especially when
    # masks leave uneven spacing. Pairing it with the mean coordinate biases slopes.
    x_fit, w_fit, _ = _rg_wtbin(ranges, b_naverage, x_pts, w_pts)
    _, _, y_fit = _rg_wtbin(ranges, b_naverage, x_pts, w_pts, y_pts)
    if x_fit.size == 0 or y_fit is None or y_fit.size == 0:
        return None

    b_order = int(params.get("b_order", 2))
    n_terms = min(b_order, int(x_fit.size))
    deg = max(0, n_terms - 1)
    active = w_fit > 0
    if int(np.sum(active)) < 1:
        return None
    coeff = np.polynomial.legendre.legfit(x_fit[active], y_fit[active], deg, w=w_fit[active])
    w_fit, coeff = _icfit_reject_legendre(
        x_fit,
        y_fit,
        w_fit,
        coeff,
        low_reject=float(params.get("b_low_reject", 2.0)),
        high_reject=float(params.get("b_high_reject", 2.0)),
        grow=float(params.get("b_grow", 1.0)),
        niterate=int(params.get("b_niterate", 3)),
    )
    active = w_fit > 0
    if int(np.sum(active)) >= 1:
        deg = min(coeff.size - 1, int(np.sum(active)) - 1)
        if deg >= 0:
            coeff = np.polynomial.legendre.legfit(
                x_fit[active], y_fit[active], deg, w=w_fit[active]
            )
    return np.asarray(coeff, dtype=np.float64)


def fit_background_line_coeffs(
    profile: np.ndarray,
    center_y: float,
    params: dict,
) -> tuple[float, float] | None:
    """
    Linear background ``b(y′) = intercept + slope * y′`` from apall band samples.

    Uses the same ICFIT sampling and sigma rejection as ``fit_background_legendre_coeffs``
    with ``b_order=2`` (two Legendre terms = constant + slope in this codebase).
    """
    line_params = dict(params)
    line_params["b_order"] = 2
    coeff = fit_background_legendre_coeffs(profile, center_y, line_params)
    if coeff is None:
        return None
    intercept = float(coeff[0])
    slope = float(coeff[1]) if coeff.size > 1 else 0.0
    return intercept, slope


def _fit_background_column(
    profile: np.ndarray,
    center_y: float,
    params: dict,
) -> np.ndarray:
    """One dispersion column: apall ``background=fit`` + ``b_naverage`` ICFIT."""
    coeff = fit_background_legendre_coeffs(profile, center_y, params)
    if coeff is None:
        return np.full(profile.size, np.nan, dtype=np.float64)
    y_rel = np.arange(profile.size, dtype=np.float64) - float(center_y)
    return np.polynomial.legendre.legval(y_rel, coeff)


def apall_background_sample_points(
    profile: np.ndarray,
    center_y: float,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite ICFIT ``(x, y)`` points for diagnostics (offsets relative to trace)."""
    regions = _parse_b_sample_regions(params.get("b_sample"))
    ap_l, ap_h, _ = resolve_aperture_params(params)
    x_pts, y_pts = _apall_sky_profile_at_column(profile, center_y, regions)
    if x_pts.size < 2:
        return np.array([]), np.array([])
    order = np.argsort(x_pts)
    x_pts, y_pts = x_pts[order], y_pts[order]
    w_pts = np.ones_like(x_pts)
    sample = _b_sample_to_icfit_string(params.get("b_sample"))
    ranges = _rg_parse_sample_ranges(sample, x_pts)
    b_naverage = int(params.get("b_naverage", -99))
    # A median flux belongs at the median sample coordinate, especially when
    # masks leave uneven spacing. Pairing it with the mean coordinate biases slopes.
    x_fit, w_fit, _ = _rg_wtbin(ranges, b_naverage, x_pts, w_pts)
    _, _, y_fit = _rg_wtbin(ranges, b_naverage, x_pts, w_pts, y_pts)
    if y_fit is None:
        return np.array([]), np.array([])
    return x_fit, y_fit


def fit_background(image, trace, params):
    """
    IRAF apall ``background=fit`` model (``ap_skyeval`` + ICFIT).

    Per dispersion column: linear interpolation along spatial axis, sample
    ``b_sample`` regions, ``b_naverage`` grouping (e.g. ``-99`` → one median per
    window), Legendre fit with optional sigma rejection.
    """
    ny, nx = image.shape
    b_sample = params.get("b_sample", None)
    b_order = int(params.get("b_order", 2))
    b_naverage = int(params.get("b_naverage", -99))
    b_niterate = int(params.get("b_niterate", 3))
    b_low_reject = float(params.get("b_low_reject", 2.0))
    b_high_reject = float(params.get("b_high_reject", 2.0))
    b_grow = float(params.get("b_grow", 1.0))

    if b_sample is None:
        return np.zeros_like(image)

    if not _parse_b_sample_regions(b_sample):
        return np.zeros_like(image)

    ap_l, ap_h, _ = resolve_aperture_params(params)
    ap_rel = (-float(ap_l), float(ap_h))
    background_2d = np.zeros_like(image)
    trace_arr = np.asarray(trace, dtype=np.float64) if trace is not None else np.full(nx, ny // 2)

    for x in range(nx):
        background_2d[:, x] = _fit_background_column(
            image[:, x],
            float(trace_arr[x]),
            params,
        )

    return background_2d

def run_apall(input_fits, params_dict, output_txt, plot=False, plot_trace=False, plot_background=False, verbose=False, *, variance=None, bad_mask=None, background=None, background_flux_variance=None, diagnostics=None):
    """Return extracted flux, standard error, and trace polynomial coefficients.

    If supplied, ``diagnostics`` is a mutable dictionary populated with the
    actual trace, background image, profile, variance, and aperture bounds.
    This optional output does not change the extraction or its return values.
    """
    # Preserve precision when subtracting a bright background from a faint source.
    image = np.asarray(fits.getdata(input_fits), dtype=np.float64)
    params = params_dict


#    print("PARAMS: ", params)
    center = float(params.get('center', image.shape[0] // 2))

    gain = float(params.get('gain', 1))
    var_floor = float(params.get('var_floor', 1.0))
    if gain <= 0:
        raise ValueError("gain must be positive (electrons per input count)")
    var_image = (np.maximum(image, 0.) / gain + (float(params.get("read_noise", 0.)) / gain)**2
                 if variance is None else np.asarray(variance, dtype=float))
    var_image = np.maximum(var_image, var_floor) if variance is None else var_image
    if var_image.shape != image.shape:
        raise ValueError("Variance shape mismatch")
    if bad_mask is not None:
        bad = np.asarray(bad_mask, dtype=bool)
        if bad.shape != image.shape:
            raise ValueError("Mask shape mismatch")
        var_image = np.where(bad, np.inf, var_image)
        image = np.where(bad, np.nan, image)


    # Find trace polynomial coefficients
    t_nsum = int(params.get('t_nsum', 50))
    t_step = int(params.get('t_step', 20))
    t_nlost = int(params.get('t_nlost', 9))
    t_order = int(params.get('t_order', 3))
    t_sample = params.get('t_sample', "0:1200")
    t_niterate = int(params.get('t_niterate', 3))
    t_low_reject = float(params.get('t_low_reject', 3.0))
    t_high_reject = float(params.get('t_high_reject', 3.0))

    t_regions = []
    t_sample = t_sample.strip('\"')
    bounds = t_sample.split(':')
#    print("B_SAMPLE: ", params.get('b_sample'))
#    print("BOUNDS: ", bounds)
    if len(bounds) == 2:
        try:
            start = int(float(bounds[0]))
            end = int(float(bounds[1]))
            if start > end:
                start, end = end, start
            t_regions.append((start, end))
        except:
            pass

    if not t_regions:
        raise ValueError("Invalid trace sample range")

    threshold = float(params.get("threshold", params.get("sn_threshold", 0.0)))
    _, _, width_for_trace = resolve_aperture_params(params)
    t_width = float(params.get("t_width", params.get("width", width_for_trace)))
    radius = float(params.get("radius", 10.0))

    center_x = int(params.get("line", image.shape[1] // 2))

    ny, nx = image.shape

    if verbose:
        print("PLOT: ", plot, plot_trace, plot_background)
    if plot_trace:
        import io

        plot = True
        fig, axs_array = plt.subplots(4, 1, figsize=(12, 8))
        axs = list(axs_array)  # Ensure axs is a list
    else:
        axs = None

    # Optional: allow external trace coefficients (b,c,d) to override trace finding.
    # This is useful for ML-driven trace prediction (Stage 3 spectrum-first training),
    # and avoids re-fitting the trace from the image when a predicted trace is available.
    use_external_trace = all(k in params for k in ("trace_b", "trace_c", "trace_d"))
    if use_external_trace:
        leg_coeff, x_vals, y_vals, outlier_mask = None, None, None, None
    else:
        leg_coeff, x_vals, y_vals, outlier_mask = find_trace(
            image,
            center_guess=center,
            start_x=center_x,
            t_nsum=t_nsum,
            t_step=t_step,
            t_nlost=t_nlost,
            t_order=t_order,
            t_regions=t_regions,
            t_niterate=t_niterate,
            t_low_reject=t_low_reject,
            t_high_reject=t_high_reject,
            t_width=t_width,
            radius=radius,
            threshold=threshold,
            params=params,
            plot=plot,
            axs=axs,
            verbose=verbose,
        )

    x = np.arange(nx)
    y = np.arange(ny)

    if use_external_trace:
        x_norm = np.linspace(-1.0, 1.0, nx)
        b = float(params["trace_b"])
        c = float(params["trace_c"])
        d = float(params["trace_d"])
        offset = (
            b * x_norm
            + c * 0.5 * (3.0 * x_norm**2 - 1.0)
            + d * 0.5 * (5.0 * x_norm**3 - 3.0 * x_norm)
        )
        offset -= np.mean(offset)
        trace_center = center + offset
    elif leg_coeff is not None:
        trace_center = np.polynomial.legendre.legval(x, leg_coeff)
    else:
        trace_center = np.full(nx, center)

    if verbose:
        print("Params: ", params)
    background_fit_2d = fit_background(image, trace_center, params) if background is None else np.asarray(background, dtype=float)
    if background_fit_2d.shape != image.shape:
        raise ValueError("Background shape mismatch")

    sub_image = image - background_fit_2d

    profile, ap_low, ap_high, width, extract_method, _psf_sigma = build_extraction_profile(
        ny, nx, trace_center, params
    )

    spectrum, var_spectrum = extract_spectrum_from_profile(
        sub_image,
        var_image,
        profile,
        method=extract_method,
        coverage=aperture_coverage(ny, trace_center, ap_low, ap_high),
    )

    _, _, valid = aperture_validity_mask(trace_center, ap_low, ap_high, ny)
    spectrum, var_spectrum = apply_aperture_validity(spectrum, var_spectrum, valid)
    if background_flux_variance is not None:
        bg_var = np.asarray(background_flux_variance, dtype=float)
        if bg_var.shape != (nx,) or (bg_var < 0).any() or not np.isfinite(bg_var).all():
            raise ValueError("Invalid propagated background variance")
        var_spectrum += bg_var
    err_spectrum = np.sqrt(var_spectrum)

    np.savetxt(output_txt, np.transpose([spectrum.astype(np.float32), err_spectrum.astype(np.float32)]))

    if plot_trace:
        # Bottom: Blue background-subtracted image with aperture and background bounds
        if leg_coeff is not None:
            zscale = ZScaleInterval()
            norm = ImageNormalize(sub_image, interval=zscale, stretch=LinearStretch())

            axs[2].imshow(sub_image, origin='lower', cmap='gray', norm=norm, aspect='auto')

            if leg_coeff is not None:
                fit_trace = np.polynomial.legendre.legval(np.arange(nx), leg_coeff)

            ap_lower = fit_trace - ap_low
            ap_upper = fit_trace + ap_high
            axs[2].plot(np.arange(nx), ap_lower, color='blue', linestyle='-')
            axs[2].plot(np.arange(nx), ap_upper, color='blue', linestyle='-')

            b_regions = []
            b_sample_str = str(params["b_sample"]).strip().strip('"').strip("'")
            for part in b_sample_str.split(','):
                part = part.strip()
                bounds = part.split(':')
                if len(bounds) == 2:
                    try:
                        start = float(bounds[0].strip())
                        end = float(bounds[1].strip())
                        if start > end:
                            start, end = end, start
                        lower = fit_trace + start
                        upper = fit_trace + end
                        axs[2].plot(np.arange(nx), lower, color='red', linestyle='--')
                        axs[2].plot(np.arange(nx), upper, color='red', linestyle='--')
                        #b_regions.append((start, end))
                    except:
                        pass

            axs[2].set_xlabel('X pixel')
            axs[2].set_ylabel('Y pixel')

        axs[3].plot(np.arange(nx), spectrum)
        
        plt.savefig(str(output_txt) + ".trace.png")
        plt.show()

    if plot_background:
        plt.figure(figsize=(18, 6))
        plt.subplot(1, 3, 1)
        plt.title("Original 2D Image")
        plt.imshow(fits.getdata(input_fits), origin='lower', aspect='auto', cmap='gray', interpolation='nearest')
        plt.xlabel('X (dispersion)')
        plt.ylabel('Y (spatial)')

        plt.subplot(1, 3, 2)
        plt.title("Background Model")
        plt.imshow(background_fit_2d, origin='lower', aspect='auto', cmap='viridis', interpolation='nearest')
        plt.xlabel('X (dispersion)')
        plt.ylabel('Y (spatial)')

        plt.subplot(1, 3, 3)
        plt.title("2D Image with Fitted Trace")
        plt.imshow(image, origin='lower', aspect='auto', cmap='gray', interpolation='nearest')
        plt.plot(x, trace_center, 'r-', label='Fitted Trace')
        plt.xlabel('X (dispersion)')
        plt.ylabel('Y (spatial)')
        plt.legend()

        plt.tight_layout()
        plt.show()

    if diagnostics is not None:
        diagnostics.update(trace=trace_center.copy(), background=background_fit_2d.copy(),
                           profile=profile.copy(), variance=var_spectrum.copy(),
                           ap_low=ap_low, ap_high=ap_high)
    # Return the trace polynomial coefficients
    return spectrum, err_spectrum, leg_coeff
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--parfile', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--plot-trace', action='store_true')
    parser.add_argument('--plot-background', action='store_true')
    args = parser.parse_args()

    params = read_par_file(args.parfile)
    run_apall(
        args.input,
        params,
        args.output,
        plot=args.plot_trace or args.plot_background,
        plot_trace=args.plot_trace,
        plot_background=args.plot_background,
        verbose=True,
    )

if __name__ == '__main__':
    main()
