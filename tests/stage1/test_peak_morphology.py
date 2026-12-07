import numpy as np

from ai_extract.training.peak_morphology import (
    fwhm_pixels,
    fwhm_pixels_local,
    find_peaks_with_morphology,
    residual_profile,
)


def test_fwhm_narrow_peak():
    prof = np.zeros(160)
    prof[80] = 100.0
    prof[79] = 50.0
    prof[81] = 50.0
    res, _ = residual_profile(prof)
    w = fwhm_pixels(res, 80)
    assert 2 <= w <= 6


def test_local_fwhm_narrow_on_host_slope():
    """SN on galaxy slope: local BG + d2 bounds -> SN FWHM < host FWHM."""
    prof = np.zeros(160)
    for y in range(65, 100):
        prof[y] = 200.0 + 12.0 * (y - 65)
    prof[69] = 1200.0
    prof[88] = 3500.0
    prof[87] = 3000.0
    prof[89] = 2800.0
    w_sn, _, _ = fwhm_pixels_local(prof, 69, all_peaks=np.array([69, 88]), y_lo=60, y_hi=100)
    w_gal, _, _ = fwhm_pixels_local(prof, 88, all_peaks=np.array([69, 88]), y_lo=60, y_hi=100)
    assert w_sn < w_gal


def test_find_peaks_returns_fwhm():
    prof = np.zeros(160)
    prof[70] = 5.0
    prof[71] = 8.0
    prof[72] = 5.0
    prof[95] = 50.0
    prof[94] = 30.0
    prof[96] = 30.0
    peaks = find_peaks_with_morphology(prof, arm_id=0, k=3)
    assert len(peaks) >= 1
    assert all(p.fwhm_pix > 0 for p in peaks)
    assert any(p.fwhm_pix >= 1.0 for p in peaks)
