import numpy as np

from ai_extract.models.shared.paired_peaks import MatchedPeakPair, _is_artifact_pair
from ai_extract.training.center_algorithms import predict_classical_center, is_broad_plateau
from ai_extract.training.peak_morphology import PeakMeasurement


def _peak(y: float, fwhm: float = 6.0, snr: float = 100.0) -> PeakMeasurement:
    return PeakMeasurement(
        y_px=y,
        y_norm=y / 159.0,
        prominence=100.0,
        scipy_width=2.0,
        fwhm_pix=fwhm,
        sharpness=1.0,
        valley_depth=0.0,
        local_snr=snr,
        rel_brightness=1.0,
        arm_id=0,
    )


def _pair(y: float, fwhm: float, snr_b: float, snr_r: float) -> MatchedPeakPair:
    b = _peak(y, fwhm, snr_b)
    r = _peak(y, fwhm, snr_r)
    return MatchedPeakPair(
        y_blue=y,
        y_red=y,
        y_mean=y,
        dy=0.0,
        sep_consistency=1.0,
        blue=b,
        red=r,
        score_narrow=1.0,
        score_prom=100.0,
    )


def test_artifact_pair_asymmetric_snr():
    spike = _pair(50.0, 6.0, 212.0, 58.0)
    sn = _pair(69.0, 6.0, 112.0, 37.0)
    assert _is_artifact_pair(spike)
    assert not _is_artifact_pair(sn)


def test_plateau_fallback_only_when_reg_far_from_pair():
    broad = [_pair(65.0, 42.0, 50.0, 50.0)]
    assert is_broad_plateau(broad)
    narrow_agree = [_pair(74.0, 8.0, 80.0, 80.0)]
    assert not is_broad_plateau(narrow_agree)

