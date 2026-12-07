"""``b_sample`` list form must affect apall background (Stage 4 training)."""
from __future__ import annotations

import numpy as np
import pytest

from ai_extract.training.stage4_extraction import STAGE4_BG_ORDER, trace_params_to_apall_dict
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.utils.simple_apall import _parse_b_sample_regions, _pixel_overlap_weights, fit_background


def test_parse_b_sample_list_of_four():
    regions = _parse_b_sample_regions([-15.0, -10.0, 10.0, 15.0])
    assert regions == [(-15.0, -10.0), (10.0, 15.0)]


def test_parse_b_sample_iraf_string():
    regions = _parse_b_sample_regions('"-15.0:-10.0,10.0:15.0"')
    assert regions == [(-15.0, -10.0), (10.0, 15.0)]


def test_stage4_trace_params_use_linear_background():
    params = trace_params_to_apall_dict(
        TraceFinderParams(),
        center_px=80.0,
        width_px=1.0,
        b_sample=[-18.0, -7.0, 7.0, 18.0],
        nx=1200,
    )
    assert params["b_order"] == STAGE4_BG_ORDER == 2
    assert params["b_naverage"] == -99


def test_fit_background_depends_on_b_sample_list():
    ny, nx = 160, 64
    image = np.random.default_rng(0).normal(100.0, 5.0, (ny, nx)).astype(np.float64)
    trace = np.full(nx, 80.0)
    kw = {"b_order": STAGE4_BG_ORDER}
    bg_narrow = fit_background(image, trace, {"b_sample": [-12.0, -8.0, 8.0, 12.0], **kw})
    bg_wide = fit_background(image, trace, {"b_sample": [-25.0, -15.0, 15.0, 25.0], **kw})
    assert np.nanmax(np.abs(bg_narrow - bg_wide)) > 0.0


def test_b_naverage_minus_99_yields_two_fit_points_per_window():
    """``b_naverage=-99`` → one median per ``b_sample`` region (IRAF apall mode)."""
    ny, nx = 200, 8
    rng = np.random.default_rng(1)
    image = rng.normal(50.0, 2.0, (ny, nx))
    trace = np.full(nx, 100.0)
    params = {
        "b_sample": [-20.0, -10.0, 10.0, 20.0],
        "b_order": 2,
        "b_naverage": -99,
        "b_niterate": 0,
        "width": 6.0,
        "lower": -3.0,
        "upper": 3.0,
    }
    from ai_extract.utils.simple_apall import apall_background_sample_points

    xf, yf = apall_background_sample_points(image[:, 0], trace[0], params)
    assert xf.size == 2
    assert yf.size == 2


def test_one_pixel_region_overlaps_at_most_two_rows():
    ny = 160
    center = 80.35
    lo = center - 10.2
    hi = lo + 1.0
    w = _pixel_overlap_weights(ny, lo, hi)
    rows = np.flatnonzero(w > 0.0)
    assert rows.size <= 2
    assert np.sum(w) == pytest.approx(1.0, abs=1e-8)
