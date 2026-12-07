import numpy as np

from ai_extract.training.center_algorithms import _argmax_y
from ai_extract.training.stage1_bounds import sn_pos_sample_bounds


def test_sn_pos_sample_bounds_inside_chip():
    lo, hi = sn_pos_sample_bounds()
    assert lo >= 68.0
    assert hi <= 92.0
    assert lo < hi


def test_argmax_rejects_band_edge_ramp():
    """Monotonic ramp peaking at y=95 should not pick 95 after edge guard."""
    prof = np.zeros(160)
    for y in range(65, 100):
        prof[y] = float(y - 65)
    y = _argmax_y(prof)
    assert y < 93.0
    assert y > 67.0


