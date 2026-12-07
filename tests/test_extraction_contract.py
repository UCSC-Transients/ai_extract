"""Independent measurement checks: supplied profiles, analytic sums, noise realizations."""
import numpy as np
import pytest

from ai_extract.extraction import extract_selected
from ai_extract.validation.science_metrics import relative_flux_error, host_contamination, population_gates


def fixture_arrays():
    # Deliberately asymmetric measured profile, independent of the Gaussian helper.
    p = np.zeros((15, 4))
    p[5:10] = np.array([.05, .2, .4, .25, .1])[:, None]
    truth = np.array([100., 170., -20., 90.])
    return p, truth, np.full_like(p, 9.), np.full(4, 7.)


def test_integrated_flux_variance_mask_and_negative_measurements():
    p, truth, var, trace = fixture_arrays()
    bad = np.zeros_like(p, dtype=bool)
    bad[7, 0] = True
    data = p*truth + 12.
    data[7, 0] = 1e8  # cosmic ray excluded by supplied upstream mask
    result = extract_selected(data, var, trace=trace, target_id="selected-supernova",
        background=np.full_like(p,12.), profile=p, bad_mask=bad)
    np.testing.assert_allclose(result.flux, truth, atol=1e-12)
    expected = 9./np.sum(p**2 * ~bad, axis=0)
    np.testing.assert_allclose(result.variance, expected)
    assert result.metadata["target_reselection"] is False
    assert result.flux[2] < 0


def test_fractional_aperture_sum_uses_detector_noise():
    data = np.arange(9.)[:, None] * np.ones((1,2))
    result = extract_selected(data, np.full_like(data,4.), trace=np.full(2,4.),
        target_id="A", background=np.zeros_like(data), method="sum", ap_low=1., ap_high=1.)
    # Half of pixels 3 and 5 plus all of pixel 4.
    np.testing.assert_allclose(result.flux, .5*3+4+.5*5)
    np.testing.assert_allclose(result.variance, 4*(.25+1+.25))
    result2 = extract_selected(data, np.full_like(data,16.), trace=np.full(2,4.),
        target_id="A", background=np.zeros_like(data), method="sum", ap_low=1., ap_high=1.)
    np.testing.assert_allclose(result2.variance, result.variance*4)


def test_uncertainty_coverage_over_independent_noise_draws():
    rng = np.random.default_rng(812)
    p, truth, var, trace = fixture_arrays()
    z = []
    for _ in range(500):
        r = extract_selected(p*truth + rng.normal(0,3.,p.shape), var, trace=trace,
            target_id="A", profile=p, background=np.zeros_like(p))
        z.extend(((r.flux-truth)/np.sqrt(r.variance)).tolist())
    assert abs(np.mean(z)) < .08
    assert .9 < np.std(z) < 1.1
    assert .64 < np.mean(np.abs(z)<1) < .72


def test_selected_trace_never_switches_to_brighter_neighbor():
    p, truth, var, trace = fixture_arrays()
    data = p*truth
    data[1] = 1e7
    r = extract_selected(data,var,trace=trace,target_id="faint",profile=p,background=np.zeros_like(p))
    np.testing.assert_allclose(r.flux,truth)
    assert r.metadata["target_id"] == "faint"
    with pytest.raises(ValueError, match="identifier"):
        extract_selected(data,var,trace=trace,target_id="",profile=p,background=np.zeros_like(p))


def test_relative_metric_allows_one_scale_but_not_color_or_arm_steps():
    ref = np.linspace(50.,150.,200)
    assert relative_flux_error(ref*8,ref)["pass"]
    assert not relative_flux_error(ref*np.linspace(.8,1.2,200),ref)["pass"]
    assert not relative_flux_error(ref*np.r_[np.ones(100),np.full(100,1.2)],ref)["pass"]
    broken = ref.copy(); broken[0] = np.nan
    assert not relative_flux_error(broken,ref)["pass"]


def test_population_thresholds_and_contamination_do_not_hide_failures():
    assert host_contamination(np.array([1.,-1.]), np.array([20.,20.])) == .05
    base = dict(success=True, correct_target=True, human_extractable=True,relative_pass=True,contamination=0.)
    rows = [dict(base) for _ in range(100)]
    assert population_gates(rows)["pass"]
    rows[0]["correct_target"] = False
    assert not population_gates(rows)["pass"]
    rows[0]["correct_target"] = True
    for r in rows[:10]: r["contamination"] = .051
    assert not population_gates(rows)["pass"]  # exactly 10% is not less than 10%
