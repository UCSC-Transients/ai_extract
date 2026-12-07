import numpy as np

from ai_extract.training.tail_metrics import compute_tail_metrics


def test_tail_metrics_gate():
    true = np.array([80.0, 80.0, 80.0, 80.0])
    pred = np.array([80.5, 80.2, 90.0, 95.0])
    m = compute_tail_metrics(pred, true, gate_median=1.0, gate_p90=2.0, gate_n_tail_5=0)
    assert m.n == 4
    assert m.n_tail_5px >= 1
    assert not m.passes_gate
