import torch
import torch.nn.functional as F


def _bin_1d(x: torch.Tensor, bin_size: int) -> torch.Tensor:
    n = (x.numel() // bin_size) * bin_size
    if n <= 0:
        return x
    xb = x[:n].view(-1, bin_size).mean(dim=1)
    return xb


def _gaussian_smooth_1d(x: torch.Tensor, sigma: float = 5.0) -> torch.Tensor:
    sigma = float(sigma)
    if sigma <= 0:
        return x
    kernel_size = int(6 * sigma + 1)
    if kernel_size < 3:
        return x
    half = kernel_size // 2
    t = torch.arange(-half, half + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    k = k.view(1, 1, -1)
    y = x.view(1, 1, -1)
    return F.conv1d(y, k, padding=half).view(-1)


def _normalize_robust(x: torch.Tensor) -> torch.Tensor:
    med = torch.nanmedian(x)
    mad = torch.nanmedian(torch.abs(x - med)) + 1e-6
    return (x - med) / mad


def spectrum_loss(
    pred: torch.Tensor,
    truth: torch.Tensor,
    err: torch.Tensor | None = None,
    *,
    bin_size: int = 10,
    smooth_sigma: float = 5.0,
    neg_bin_size: int = 25,
    neg_snr_clip: float = 5.0,
    w_shape: float = 1.5,
    w_reg: float = 0.5,
    w_grad: float = 0.75,
    w_neg: float = 1.5,
    w_raw: float = 0.15,
    neg_tail_power: float = 2.0,
    w_sn: float = 0.05,
    w_nan: float = 50.0,
    sn_gate_shape: float = 0.15,
    sn_gate_reg: float = 0.15,
    w_oversub: float = 0.0,
    w_neg_resid: float = 0.0,
    neg_resid_clip: float = 2.0,
    w_median: float = 0.0,
    w_neg_frac: float = 0.0,
) -> dict:
    """
    Spectrum-first objective.

    Key design:
    - Operates mostly on normalized + binned spectra (shape/features dominate).
    - Small median-centered raw term penalizes global offset/scale errors without dominating shape.
    - Penalizes a persistently negative smoothed/binned continuum; tail is steeper via neg_tail_power.
    """
    out: dict[str, torch.Tensor] = {}

    pred = pred.view(-1)
    truth = truth.view(-1)

    finite_mask = torch.isfinite(pred) & torch.isfinite(truth)
    if finite_mask.sum() < max(10, pred.numel() // 10):
        out["nan"] = torch.tensor(1.0, device=pred.device, dtype=pred.dtype)
        z = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        for k in ("reg", "shape", "grad", "raw", "neg", "neg_resid", "oversub", "median", "neg_frac", "sn"):
            out[k] = z
        out["total"] = w_nan * out["nan"]
        return out

    pred_f = pred[finite_mask]
    truth_f = truth[finite_mask]

    # Robust normalization encourages matching spectral features over scale.
    pn = _normalize_robust(pred_f)
    tn = _normalize_robust(truth_f)

    # Binned regression term (robust).
    pb = _bin_1d(pn, bin_size)
    tb = _bin_1d(tn, bin_size)
    out["reg"] = F.smooth_l1_loss(pb, tb, beta=1.0)

    # Shape term (cosine distance).
    out["shape"] = 1.0 - F.cosine_similarity(pb.unsqueeze(0), tb.unsqueeze(0)).mean()

    # Gradient / feature term to discourage galaxy-only smooth matches.
    pg = _bin_1d(pn[1:] - pn[:-1], bin_size)
    tg = _bin_1d(tn[1:] - tn[:-1], bin_size)
    out["grad"] = F.smooth_l1_loss(pg, tg, beta=1.0)

    # Sub-dominant amplitude: median-subtracted, binned (reduces pure scaling/offset gaming).
    pred_med = torch.nanmedian(pred_f)
    truth_med = torch.nanmedian(truth_f)
    pr = pred_f - pred_med
    trr = truth_f - truth_med
    pb_raw = _bin_1d(pr, bin_size)
    tb_raw = _bin_1d(trr, bin_size)
    out["raw"] = F.smooth_l1_loss(pb_raw, tb_raw, beta=1.0)

    # Negative-continuum penalty: smooth -> bin -> penalize sustained negative bins (heavy tail).
    smooth_pred = _gaussian_smooth_1d(pred_f, sigma=smooth_sigma)
    spb = _bin_1d(smooth_pred, neg_bin_size)
    pwr = float(neg_tail_power)
    if err is not None:
        err = err.view(-1)
        err_f = err[finite_mask]
        smooth_err = _gaussian_smooth_1d(err_f, sigma=smooth_sigma)
        seb = _bin_1d(smooth_err, neg_bin_size).clamp_min(1e-6)
        neg = F.relu((-spb / seb) - neg_snr_clip)
        out["neg"] = (neg.clamp_min(0.0) ** pwr).mean()
    else:
        neg = F.relu(-spb)
        out["neg"] = (neg ** pwr).mean()

    # Residual-based negatives: penalize pred << truth (oversubtraction).
    resid = pred_f - truth_f
    if err is not None:
        err_f = err[finite_mask].clamp_min(1e-6)
        oversub = F.relu((truth_f - pred_f) / err_f - float(neg_resid_clip))
        neg_res = F.relu((-resid) / err_f - float(neg_resid_clip))
        out["oversub"] = (oversub ** pwr).mean()
        out["neg_resid"] = (neg_res ** pwr).mean()
        neg_frac = (resid < -err_f).float().mean()
        out["neg_frac"] = neg_frac
    else:
        out["oversub"] = (F.relu(truth_f - pred_f) ** pwr).mean()
        out["neg_resid"] = (F.relu(-resid) ** pwr).mean()
        out["neg_frac"] = (resid < 0).float().mean()

    out["median"] = F.smooth_l1_loss(
        torch.median(pred_f) - torch.median(truth_f),
        torch.tensor(0.0, device=pred.device, dtype=pred.dtype),
        beta=1.0,
    )

    # S/N efficiency loss (sub-dominant, gated).
    out["sn"] = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    if err is not None:
        err = err.view(-1)
        err_f = err[finite_mask].clamp_min(1e-6)
        noise = (pred_f - smooth_pred).abs() + 1e-6
        measured_sn = smooth_pred.abs() / noise
        ideal_sn = truth_f.abs() / err_f
        sn_ratio = measured_sn / (ideal_sn + 1e-6)
        sn_eff_loss = ((1.0 - torch.clamp(sn_ratio, max=1.0)) ** 2).mean()
        if (out["shape"].detach() < sn_gate_shape) and (out["reg"].detach() < sn_gate_reg):
            out["sn"] = sn_eff_loss

    out["nan"] = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    out["total"] = (
        w_reg * out["reg"]
        + w_shape * out["shape"]
        + w_grad * out["grad"]
        + w_raw * out["raw"]
        + w_neg * out["neg"]
        + w_neg_resid * out["neg_resid"]
        + w_oversub * out["oversub"]
        + w_median * out["median"]
        + w_neg_frac * out["neg_frac"]
        + w_sn * out["sn"]
        + w_nan * out["nan"]
    )
    return out

