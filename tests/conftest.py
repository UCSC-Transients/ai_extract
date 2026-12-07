from __future__ import annotations

import os
import sys
import tempfile
_test_workspace = tempfile.TemporaryDirectory(prefix="aiextract-test-workspace-")
os.environ.setdefault("AIEXTRACT_WORKSPACE", _test_workspace.name)

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REPO_AI = os.path.join(ROOT, "ai_extract")


@pytest.fixture
def repo_ai():
    return REPO_AI


@pytest.fixture
def tiny_fits_pair(tmp_path):
    """Minimal 160x1200 FITS pair for dataset tests."""
    ny, nx = 160, 1200
    (tmp_path / "spectra").mkdir(parents=True, exist_ok=True)
    for name in ("obs0001b.fits", "obs0001r.fits"):
        data = np.random.randn(ny, nx).astype(np.float32)
        fits.PrimaryHDU(data).writeto(tmp_path / "spectra" / name, overwrite=True)
    csv = pd.DataFrame(
        [{
            "blue_image": "spectra/obs0001b.fits",
            "red_image": "spectra/obs0001r.fits",
            "center_y": 80.0,
            "seeing_arcsec": 2.0,
        }]
    )
    csv.to_csv(tmp_path / "input_params.csv", index=False)
    return tmp_path


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    from ai_extract.batch_generate_spectra import run_batch
    root = tmp_path_factory.mktemp("synthetic-sealed")
    run_batch(n=6, output_dir=str(root), seed=42)
    return root
