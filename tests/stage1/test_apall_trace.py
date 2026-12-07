"""simple_apall find_trace spine helper."""
import numpy as np
from astropy.io import fits

from ai_extract.training.apall_trace import find_trace_spine_detail, find_trace_spine_y
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.paths import artificial_data_root
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.utils.center1d import center1d
from ai_extract.utils.simple_apall import find_peak_near


def test_find_trace_spine_curved_on_slanted_ridge():
    ny, nx = 160, 120
    img = np.zeros((ny, nx), dtype=np.float64)
    center = 80.0
    for x in range(nx):
        yc = center + 0.02 * (x - nx / 2)
        yi = int(np.clip(round(yc), 0, ny - 1))
        img[yi - 1 : yi + 2, x] += 200.0
    y = find_trace_spine_y(img, center, verbose=False)
    assert not np.allclose(y, center)
    assert y.max() - y.min() > 0.3


def test_center1d_on_bright_monotone_ridge():
    """Regression: center1d must lock onto argmax on a clear ridge."""
    prof = np.full(160, 1000.0)
    for y, flux in zip([77, 78, 79, 80, 81], [23060.0, 28791.0, 37071.0, 45030.0, 51253.0]):
        prof[y] = flux
    peak, sn = center1d(80.35, prof, 5.0, radius=10.0, threshold=0.0)
    assert peak is not None
    assert abs(peak - 81.0) < 2.0
    assert sn is not None


def test_find_peak_near_argmax_on_bright_monotone_ridge():
    """Legacy parabola helper still used elsewhere."""
    prof = np.full(160, 1000.0)
    for y, flux in zip([77, 78, 79, 80, 81], [23060.0, 28791.0, 37071.0, 45030.0, 51253.0]):
        prof[y] = flux
    peak, sn = find_peak_near(prof, 80.35, 2.5)
    assert peak is not None
    assert abs(peak - 81.0) < 2.0
    assert sn is not None


def test_obs0231_blue_trace_covers_most_of_chip():
    from pathlib import Path
    fixture = np.load(Path(__file__).parents[1] / "fixtures/trace_obs0231.npz")
    cy = float(fixture["center"])
    bimg = fixture["image"]
    detail = find_trace_spine_detail(
        bimg,
        cy,
        trace_params=TraceFinderParams(t_nsum=55, t_step=19, t_nlost=9),
    )
    assert detail.n_samples >= 40
    assert detail.x_samples.min() < 100
    assert detail.x_samples.max() > 1000
