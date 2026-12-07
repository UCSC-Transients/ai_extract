"""Galaxy-at-aperture background loss: block-residual bias (continuum-masked)."""
from __future__ import annotations

import numpy as np

DEFAULT_BIN_SIZE = 25
DEFAULT_BLOCK_BIAS_PX = 100
DEFAULT_SKY_DOM_K = 5.0
DEFAULT_NOISE_FLOOR_COUNTS = 1.0
DEFAULT_HUBER_DELTA_SIGMA = 3.0
MIN_GAL_AMP_COUNTS = 1e-3
MIN_SN_AMP_COUNTS = 1e-6
SN_LEAK_CORR_MIN = 0.25
SN_LEAK_GAIN = 5.0
LINE_HALF_WIDTH = 1


def _normalize_robust(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med))) + 1e-6
    return (x - med) / mad


def _bin_1d(x: np.ndarray, bin_size: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    bs = max(1, int(bin_size))
    n = (x.size // bs) * bs
    if n < bs:
        return x
    return x[:n].reshape(-1, bs).mean(axis=1)


def _block_means(r: np.ndarray, block_px: int) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64).ravel()
    bs = max(1, int(block_px))
    n = (r.size // bs) * bs
    if n < bs:
        return np.array([], dtype=np.float64)
    return r[:n].reshape(-1, bs).mean(axis=1)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2:
        return float("nan")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    cos = float(np.dot(a, b) / (na * nb))
    cos = float(np.clip(cos, -1.0, 1.0))
    return 1.0 - cos


def _noise_block_scale(residual: np.ndarray, block_px: int) -> float:
    """
    Expected magnitude of |block_mean(noise)| under the null.

    Uses robust pixel σ on the continuum residual (MAD), then σ/√B so pure
    noise yields L_block ≈ 0.67 regardless of galaxy strength or noise level.
    """
    r = np.asarray(residual, dtype=np.float64).ravel()
    if r.size < 3:
        return DEFAULT_NOISE_FLOOR_COUNTS
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    pixel_sigma = max(mad * 1.4826, DEFAULT_NOISE_FLOOR_COUNTS)
    block_sigma = pixel_sigma / np.sqrt(max(1.0, float(block_px)))
    floor = DEFAULT_NOISE_FLOOR_COUNTS / np.sqrt(max(1.0, float(block_px)))
    return max(block_sigma, floor)


def _huber_clip_residual(residual: np.ndarray, *, delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA) -> np.ndarray:
    """
    Clip large residual excursions with a Huber-like cap.

    Keeps small residuals unchanged and limits extreme noisy spikes so they
    do not dominate block statistics.
    """
    r = np.asarray(residual, dtype=np.float64).ravel()
    if r.size < 3:
        return r
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    sigma = max(mad * 1.4826, DEFAULT_NOISE_FLOOR_COUNTS)
    delta = max(float(delta_sigma) * sigma, 1e-6)
    return np.clip(r, -delta, delta)


def continuum_mask(
    *,
    n: int,
    sky_ap: np.ndarray | None = None,
    gal_truth: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
    line_half_width: int = LINE_HALF_WIDTH,
) -> np.ndarray:
    """True = use column in shape/bias terms (exclude sky lines and sky-dominated cols)."""
    mask = np.ones(int(n), dtype=bool)
    if sky_line_peaks:
        lw = max(0, int(line_half_width))
        for p in sky_line_peaks:
            pi = int(p)
            for d in range(-lw, lw + 1):
                j = pi + d
                if 0 <= j < n:
                    mask[j] = False
    if sky_ap is not None and gal_truth is not None:
        sky = np.asarray(sky_ap, dtype=np.float64).ravel()[:n]
        gal = np.asarray(gal_truth, dtype=np.float64).ravel()[:n]
        gal_scale = float(np.max(np.abs(gal)))
        if gal_scale >= MIN_GAL_AMP_COUNTS:
            mask &= sky <= float(sky_dom_k) * (gal_scale + 1e-6)
    if mask.sum() < 3:
        return np.ones(int(n), dtype=bool)
    return mask


def _masked_continuum(
    ext_gal: np.ndarray,
    gal_truth: np.ndarray,
    *,
    sn_truth: np.ndarray | None = None,
    sky_ap: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    e = np.asarray(ext_gal, dtype=np.float64).ravel()
    t = np.asarray(gal_truth, dtype=np.float64).ravel()
    n = min(e.size, t.size)
    if n < 3:
        return np.array([]), np.array([]), None
    e = e[:n]
    t = t[:n]
    sky = None if sky_ap is None else np.asarray(sky_ap, dtype=np.float64).ravel()[:n]
    sn = None
    if sn_truth is not None:
        sn = np.asarray(sn_truth, dtype=np.float64).ravel()[:n]
    mask = continuum_mask(
        n=n,
        sky_ap=sky,
        gal_truth=t,
        sky_line_peaks=sky_line_peaks,
        sky_dom_k=sky_dom_k,
    )
    sn_c = None if sn is None else sn[mask]
    return e[mask], t[mask], sn_c


def _positive_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3 or b.size < 3:
        return float("nan")
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def gal_ap_block_residual_loss(
    ext_gal: np.ndarray,
    gal_truth: np.ndarray,
    *,
    sky_ap: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    block_px: int = DEFAULT_BLOCK_BIAS_PX,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
    robust_shape: bool = False,
    huber_delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA,
) -> float:
    """
    ``percentile_75(|block_mean(residual)|) / noise_scale`` on the continuum mask.

    Penalizes wavelength-dependent background errors without assuming a DC offset.
    """
    e_c, t_c, _ = _masked_continuum(
        ext_gal,
        gal_truth,
        sky_ap=sky_ap,
        sky_line_peaks=sky_line_peaks,
        sky_dom_k=sky_dom_k,
    )
    if e_c.size < max(3, int(block_px)):
        return float("nan")
    residual = e_c - t_c
    if robust_shape:
        residual = _huber_clip_residual(residual, delta_sigma=huber_delta_sigma)
    block_means = _block_means(residual, block_px)
    if block_means.size < 1:
        return float("nan")
    scale = _noise_block_scale(residual, block_px)
    # p75 (not median): localized SN/bias spans few blocks; median would ignore it.
    block_stat = float(np.percentile(np.abs(block_means), 75))
    return block_stat / scale


def gal_ap_sn_leak_score(
    ext_gal: np.ndarray,
    gal_truth: np.ndarray,
    sn_truth: np.ndarray,
    *,
    sky_ap: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
) -> float:
    """
    SN flux leaking into the sky-sub aperture estimate when ``gal_truth ≈ 0``.

    Correlate ``ext_gal`` with noiseless SN truth on the continuum mask.
    """
    e_c, t_c, sn_c = _masked_continuum(
        ext_gal,
        gal_truth,
        sn_truth=sn_truth,
        sky_ap=sky_ap,
        sky_line_peaks=sky_line_peaks,
        sky_dom_k=sky_dom_k,
    )
    if e_c.size < 30 or t_c.size < 30 or sn_c is None or sn_c.size < 30:
        return 0.0
    if float(np.max(np.abs(t_c))) >= MIN_GAL_AMP_COUNTS:
        return 0.0
    if float(np.max(np.abs(sn_c))) < MIN_SN_AMP_COUNTS:
        return 0.0
    corr = _positive_corr(e_c, sn_c)
    if not np.isfinite(corr):
        return 0.0
    return max(0.0, corr - SN_LEAK_CORR_MIN) * SN_LEAK_GAIN


def gal_ap_cosine_shape_diagnostic(
    ext_gal: np.ndarray,
    gal_truth: np.ndarray,
    *,
    sky_ap: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    bin_size: int = DEFAULT_BIN_SIZE,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
) -> float:
    """Diagnostic-only cosine distance on binned robust-normalized continuum."""
    e_c, t_c, _ = _masked_continuum(
        ext_gal,
        gal_truth,
        sky_ap=sky_ap,
        sky_line_peaks=sky_line_peaks,
        sky_dom_k=sky_dom_k,
    )
    if e_c.size < 3 or float(np.max(np.abs(t_c))) < MIN_GAL_AMP_COUNTS:
        return float("nan")
    e_b = _bin_1d(_normalize_robust(e_c), bin_size)
    t_b = _bin_1d(_normalize_robust(t_c), bin_size)
    return _cosine_distance(e_b, t_b)


def gal_ap_shape_metrics(
    ext_gal: np.ndarray,
    gal_truth: np.ndarray,
    *,
    sn_truth: np.ndarray | None = None,
    sky_ap: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    block_px: int = DEFAULT_BLOCK_BIAS_PX,
    bin_size: int = DEFAULT_BIN_SIZE,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
    robust_shape: bool = False,
    huber_delta_sigma: float = DEFAULT_HUBER_DELTA_SIGMA,
) -> tuple[float, float, float, float, float]:
    """
    Returns ``(block_residual, pixel_bias, sn_leak, combined_loss, cosine_diag)``.

    Training uses ``combined_loss = block_residual`` only. ``sn_leak`` is diagnostic.
    """
    e = np.asarray(ext_gal, dtype=np.float64).ravel()
    t = np.asarray(gal_truth, dtype=np.float64).ravel()
    n = min(e.size, t.size)
    if n < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    e = e[:n]
    t = t[:n]
    sky = None if sky_ap is None else np.asarray(sky_ap, dtype=np.float64).ravel()[:n]
    mask = continuum_mask(
        n=n,
        sky_ap=sky,
        gal_truth=t,
        sky_line_peaks=sky_line_peaks,
        sky_dom_k=sky_dom_k,
    )
    e_c = e[mask]
    t_c = t[mask]
    if e_c.size < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")

    pixel_bias = float(np.median(e_c - t_c))
    block_res = gal_ap_block_residual_loss(
        e,
        t,
        sky_ap=sky,
        sky_line_peaks=sky_line_peaks,
        block_px=block_px,
        sky_dom_k=sky_dom_k,
        robust_shape=robust_shape,
        huber_delta_sigma=huber_delta_sigma,
    )
    sn_leak = 0.0
    if sn_truth is not None:
        sn_leak = gal_ap_sn_leak_score(
            e,
            t,
            sn_truth,
            sky_ap=sky,
            sky_line_peaks=sky_line_peaks,
            sky_dom_k=sky_dom_k,
        )
    cosine_diag = gal_ap_cosine_shape_diagnostic(
        e,
        t,
        sky_ap=sky,
        sky_line_peaks=sky_line_peaks,
        bin_size=bin_size,
        sky_dom_k=sky_dom_k,
    )
    combined = float(block_res) if np.isfinite(block_res) else float("nan")
    return block_res, pixel_bias, sn_leak, combined, cosine_diag


def gal_ap_spurious_rms(
    ext_gal: np.ndarray,
    gal_truth: np.ndarray,
    *,
    sn_truth: np.ndarray | None = None,
    sky_ap: np.ndarray | None = None,
    sky_line_peaks: tuple[int, ...] | list[int] | None = None,
    sky_dom_k: float = DEFAULT_SKY_DOM_K,
    bin_size: int = DEFAULT_BIN_SIZE,
) -> float:
    """Legacy alias: SN leak score when SN truth available, else 0."""
    del bin_size
    if sn_truth is None:
        return 0.0
    return gal_ap_sn_leak_score(
        ext_gal,
        gal_truth,
        sn_truth,
        sky_ap=sky_ap,
        sky_line_peaks=sky_line_peaks,
        sky_dom_k=sky_dom_k,
    )
