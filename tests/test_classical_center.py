import numpy as np

from ai_extract.training.classical_center import classical_center_y


def test_classical_prefers_chip_center_when_peaks_equal():
    img = np.zeros((160, 1200), dtype=np.float32)
    img[80, :] = 8.0
    img[110, :] = 8.0
    cy = classical_center_y(img, chip_center=80.0)
    assert cy is not None
    assert abs(cy - 80) < abs(cy - 110)


def test_classical_flat_image_fallback_in_center_band():
    img = np.zeros((160, 1200), dtype=np.float32)
    cy = classical_center_y(img, chip_center=80.0)
    assert cy is not None
    assert 50 <= cy <= 110
