"""Independent image-to-spectrum checks for diagnostic and masked background paths."""
import numpy as np
from scipy.special import ndtr
from astropy.io import fits

from ai_extract.utils.simple_apall import run_apall
from ai_extract.extraction import extract_selected


def test_masked_background_pixels_do_not_destroy_whole_columns(tmp_path):
    ny,nx=64,20
    y=np.arange(ny)[:,None]
    center=30.25
    p=ndtr((y+.5-center)/.9)-ndtr((y-.5-center)/.9)
    p=p/p.sum()
    target=np.linspace(100,200,nx)
    image=(p*target+13.+.05*y).astype(np.float32)
    bad=np.zeros_like(image,dtype=bool)
    bad[20,4]=True  # Inside lower background sampling band.
    bad[42,7]=True  # Inside upper background sampling band.
    bad[30,10]=True # In target aperture; other profile pixels remain available.
    image[bad]=1e7
    path=tmp_path/'masked.fits';fits.writeto(path,image)
    params=dict(center=center,width=6.,trace_b=0.,trace_c=0.,trace_d=0.,
        t_sample='0:20',b_sample=[-15.,-8.,8.,15.],b_order=2,b_naverage=-99,
        extraction_method='horne',psf_sigma=.9)
    var=np.full_like(image,9.);details={}
    flux,err,_=run_apall(str(path),params,str(tmp_path/'spec.txt'),variance=var,bad_mask=bad,diagnostics=details)
    assert np.isfinite(flux).all() and np.isfinite(err).all()
    np.testing.assert_allclose(flux,target,rtol=1e-6)
    alternative=extract_selected(image,var,trace=details['trace'],target_id='selected',
        profile=details['profile'],background=details['background'],bad_mask=bad,ap_low=3.,ap_high=3.)
    np.testing.assert_allclose(flux,alternative.flux,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(err**2,alternative.variance,rtol=1e-12)


def test_faint_residual_preserves_precision_after_bright_background(tmp_path):
    image=np.full((20,5),1e6,dtype=np.float32)
    image[10]+=1.
    supplied_bg=np.full(image.shape,1e6+.03,dtype=np.float64)
    path=tmp_path/'bright.fits';fits.writeto(path,image)
    params=dict(center=10.,width=4.,trace_b=0.,trace_c=0.,trace_d=0.,t_sample='0:5',extraction_method='sum')
    result,_,_=run_apall(str(path),params,str(tmp_path/'spec.txt'),variance=np.ones(image.shape),background=supplied_bg)
    np.testing.assert_allclose(result,1.-4*.03,atol=1e-9)


def test_finite_and_coarse_bin_pass_do_not_imply_native_accuracy():
    from ai_extract.tools.diagnose_extraction import metrics_for_pair

    truth=np.full(100,100.)
    # Alternating 20% errors cancel exactly in 50-pixel bins.
    flux=truth+np.tile([-20.,20.],50)
    arm=dict(truth=truth,flux=flux,error=np.ones(100),control=truth,
        control_error=np.ones(100),host_residual=np.zeros(100),
        bg_error=flux-truth,source_error=np.zeros(100))
    result=metrics_for_pair(dict(blue=arm,red=arm))
    assert result['numerically_valid']
    assert result['relative_pass']
    assert not result['native_relative_pass']
    np.testing.assert_allclose(result['native_relative_max'],.2)
