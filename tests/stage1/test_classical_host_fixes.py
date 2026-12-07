import numpy as np

from ai_extract.training.center_algorithms import predict_classical_center
from ai_extract.training.peak_morphology import find_peaks_host_aware


def _host_shoulder_profile(sn_y: int, gal_y: int, sn_amp: float = 80.0) -> np.ndarray:
    prof = np.zeros(160)
    for y in range(60, 100):
        prof[y] = 200.0 + 8.0 * (y - 60)
    prof[sn_y] += sn_amp
    prof[gal_y] += 400.0
    return prof


def test_obs250_style_prefers_sn_over_spurious_narrow():
    """SN at 70, narrow spike at 94 — morphology should not pick 94."""
    pb = np.zeros(160)
    pb[70] = 120.0
    pb[69] = 70.0
    pb[71] = 70.0
    pb[94] = 200.0
    pb[93] = 100.0
    pr = pb.copy()
    y = predict_classical_center(pb, pr)
    assert abs(y - 70.0) < 4.0


def test_host_shoulder_finds_sn_peak():
    prof = _host_shoulder_profile(88, 40, sn_amp=120.0)
    peaks = find_peaks_host_aware(prof, arm_id=0, k=5)
    ys = [p.y_px for p in peaks]
    assert any(abs(y - 88) < 5 for y in ys)
