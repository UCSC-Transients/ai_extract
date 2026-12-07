"""Trace param encode/decode round-trip."""
from ai_extract.training.trace_finder_params import TraceFinderParams
from ai_extract.training.trace_param_decode import norm_vector_to_params, params_to_norm_vector


def test_roundtrip_params():
    p = TraceFinderParams(t_order=2, t_high_reject=4.0, t_width=6.0, threshold=25.0)
    v = params_to_norm_vector(p)
    assert v.shape[0] == 9
    p2 = norm_vector_to_params(v)
    assert p2.t_order == p.t_order
    assert abs(p2.t_high_reject - p.t_high_reject) < 1e-5
    assert abs(p2.t_width - p.t_width) < 1e-5
    assert abs(p2.threshold - p.threshold) < 1e-5
