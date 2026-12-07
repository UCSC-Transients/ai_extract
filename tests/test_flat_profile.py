"""Column median sky subtract + median collapse profile."""
import numpy as np

from ai_extract.synthetic.generate import build_tilted_sky_image_fast
from ai_extract.training.center_algorithms import predict_paired_prominence
from ai_extract.utils.flat_profile import column_sky_subtract, get_collapsed_profile


def test_column_median_removes_uniform_vertical_line():
    ny, nx = 160, 1200
    img = np.zeros((ny, nx), dtype=np.float64)
    col = 400
    img[:, col] = 500.0
    img[80, 200:1000] = 20.0
    flat = column_sky_subtract(img)
    assert flat[:, col].max() < 50.0


def test_column_median_on_tilted_sky_reduces_skylines():
    ny, nx = 160, 1200
    spec = np.zeros(nx)
    spec[400:410] = 1000.0
    sky = build_tilted_sky_image_fast(spec, ny, nx)
    flat = column_sky_subtract(sky)
    assert flat.max() < 0.55 * sky.max()


def test_collapse_finds_horizontal_trace():
    ny, nx = 160, 1200
    img = np.zeros((ny, nx), dtype=np.float32)
    y_sn = 82
    img[y_sn, 200:1000] += 5.0
    prof = get_collapsed_profile(img)
    assert prof.shape == (ny,)
    assert int(np.argmax(prof)) == y_sn


def test_paired_center_on_skysub_trace():
    ny, nx = 160, 1200
    blue = np.zeros((ny, nx), dtype=np.float32)
    red = np.zeros((ny, nx), dtype=np.float32)
    y_sn = 80
    blue[y_sn, 300:900] += 4.0
    red[y_sn, 300:900] += 3.5
    flat_b = column_sky_subtract(blue)
    flat_r = column_sky_subtract(red)
    cy = predict_paired_prominence(flat_b, flat_r)
    assert abs(cy - y_sn) < 2.0
