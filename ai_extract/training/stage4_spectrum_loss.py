"""Stage 4 spectrum_loss preset — shape/relative flux primary, strong residual penalties."""
from __future__ import annotations

STAGE4_LOSS_KWARGS: dict = {
    "bin_size": 10,
    "smooth_sigma": 8.0,
    "neg_bin_size": 25,
    "neg_snr_clip": 3.0,
    "w_shape": 1.5,
    "w_reg": 0.5,
    "w_grad": 0.75,
    "w_neg": 1.0,
    "w_neg_resid": 2.5,
    "w_oversub": 2.0,
    "w_median": 0.5,
    "w_neg_frac": 0.75,
    "neg_resid_clip": 2.0,
    "neg_tail_power": 2.0,
    "w_raw": 0.1,
    "w_sn": 0.03,
    "w_nan": 50.0,
    "sn_gate_shape": 0.15,
    "sn_gate_reg": 0.15,
}

STAGE4_TOUGH_LOSS_KWARGS: dict = {
    **STAGE4_LOSS_KWARGS,
    "w_neg_resid": 4.0,
    "w_oversub": 3.0,
    "w_neg_frac": 1.25,
    "w_grad": 1.25,
    "w_shape": 1.25,
    "w_raw": 0.05,
}
