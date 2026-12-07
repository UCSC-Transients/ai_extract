"""Deploy paired_prominence fixes for val tail outliers (edge pair + no-pair host)."""
import numpy as np

from ai_extract.training.center_algorithms import _peaks_and_pairs, predict_paired_prominence
from ai_extract.training.peak_morphology import find_peaks_host_aware


def _host_shoulder_profile(sn_y: int, gal_y: int, sn_amp: float = 80.0) -> np.ndarray:
    prof = np.zeros(160)
    for y in range(60, 100):
        prof[y] = 200.0 + 8.0 * (y - 60)
    prof[sn_y] += sn_amp
    prof[gal_y] += 400.0
    return prof


def test_rejects_edge_narrow_pair_prefers_sn_shoulder():
    """obs0321/0157 pattern: spurious ultra-narrow pair at y=65, SN near y=85."""
    pb = _host_shoulder_profile(sn_y=85, gal_y=46, sn_amp=100.0)
    pr = pb.copy()
    pb[65] += 800.0
    pr[65] += 800.0
    y = predict_paired_prominence(pb, pr)
    assert abs(y - 85.0) < 4.0, f"got {y}"


def test_no_pair_morphology_finds_sn():
    """obs0390 pattern: galaxy bump only in blue; SN shoulder at y=84 in both arms."""
    pb = _host_shoulder_profile(sn_y=84, gal_y=67, sn_amp=90.0)
    pr = _host_shoulder_profile(sn_y=84, gal_y=120, sn_amp=85.0)
    _, _, _, _, pairs = _peaks_and_pairs(pb, pr)
    assert not pairs or all(abs(p.y_mean - 84) < 6 for p in pairs)
    y = predict_paired_prominence(pb, pr)
    assert abs(y - 84.0) < 3.0, f"got {y}"


def test_host_shoulder_peak_visible_to_deploy_path():
    prof = _host_shoulder_profile(88, 40, sn_amp=120.0)
    peaks = find_peaks_host_aware(prof, arm_id=0, k=5)
    ys = [p.y_px for p in peaks]
    assert any(abs(y - 88) < 5 for y in ys)
    y = predict_paired_prominence(prof, prof.copy())
    assert abs(y - 88.0) < 5.0, f"got {y}"
