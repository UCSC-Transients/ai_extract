"""Per-arm center in Stage 4 extraction."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from ai_extract.training.deploy_geometry import DeployGeometry
from ai_extract.training.trace_finder_params import TraceFinderParams


def test_extract_spectrum_pair_uses_per_arm_centers():
    from ai_extract.training.stage4_extraction import extract_spectrum_pair

    row = {"seeing_arcsec": 2.0, "blue_image": "spectra/obs0001b.fits", "red_image": "spectra/obs0001r.fits"}
    geom = DeployGeometry(
        center_blue=72.0,
        center_red=88.0,
        tp_blue=TraceFinderParams(),
        tp_red=TraceFinderParams(),
    )
    calls: list[float] = []

    def fake_arm(root, rel, params, verbose=False):
        calls.append(float(params["center"]))
        n = 100
        return np.ones(n), np.ones(n) * 0.1

    with patch("ai_extract.training.stage4_extraction.extract_spectrum_arm", side_effect=fake_arm):
        with patch(
            "ai_extract.training.stage4_extraction.resolve_mixed_id_path",
            side_effect=lambda _r, p: p,
        ):
            with patch("astropy.io.fits.getdata", return_value=np.zeros((160, 100))):
                b_spec, b_err, r_spec, r_err = extract_spectrum_pair(
                    "/tmp",
                    row,
                    geom=geom,
                    width_px=1.0,
                    b_sample=[-8.0, -2.0, 2.0, 8.0],
                )
    assert len(calls) == 2
    assert calls[0] == 72.0
    assert calls[1] == 88.0
    assert b_spec.size == r_spec.size == 100
