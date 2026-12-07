"""Sky supervision uses saved independent components, never inverted host flux."""
import numpy as np
import pandas as pd
from astropy.io import fits
from ai_extract.training.galaxy_aperture import sky_truth_2d_from_row

def test_sky_truth_is_saved_component(synthetic_dataset):
    row=pd.read_csv(synthetic_dataset/"spectra/labels.csv").iloc[0]
    sky=sky_truth_2d_from_row(data_root=str(synthetic_dataset),row=row,arm="blue",sn_trace=np.full(1200,80.),width_px=1.)
    expected=fits.getdata(synthetic_dataset/str(row.blue_bg_truth).replace("_bg.fits","_sky.fits"))
    np.testing.assert_array_equal(sky,expected)
