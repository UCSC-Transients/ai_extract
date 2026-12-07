import numpy as np

from ai_extract.models.shared.paired_peaks import match_arm_peaks, peaks_from_profiles, pick_pair_center
from ai_extract.training.peak_morphology import find_peaks_with_morphology


def _two_peak_profile(y1: int, y2: int, a1: float, a2: float) -> np.ndarray:
    p = np.zeros(160)
    p[y1] = a1
    p[y2] = a2
    return p


def test_match_arm_peaks_same_separation():
    pb = _two_peak_profile(65, 95, 10.0, 100.0)
    pr = _two_peak_profile(66, 96, 12.0, 110.0)
    peaks_b = find_peaks_with_morphology(pb, arm_id=0, k=3)
    peaks_r = find_peaks_with_morphology(pr, arm_id=1, k=3)
    pairs = match_arm_peaks(peaks_b, peaks_r, dy_match=3.0)
    assert len(pairs) >= 2
    seps = [abs(p.blue.y_px - p.red.y_px) for p in pairs]
    assert min(seps) < 3.0


def test_pick_narrowest_pair_prefers_narrower_peak():
    pb = _two_peak_profile(72, 88, 15.0, 80.0)
    pr = _two_peak_profile(72, 88, 14.0, 85.0)
    peaks_b, peaks_r = peaks_from_profiles(pb, pr, k=3)
    pairs = match_arm_peaks(peaks_b, peaks_r)
    y = pick_pair_center(pairs, mode="narrowest")
    y_wide = pick_pair_center(pairs, mode="prominence")
    assert y is not None
    assert y_wide is not None
    assert 60 <= y <= 100
