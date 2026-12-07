"""Stage 4 tough-example tagging and b_sample parsing."""
from __future__ import annotations

import pandas as pd

from ai_extract.training.stage4_tough_examples import (
    ToughExampleCriteria,
    annotate_labels_df,
    tough_indices_for_dataset,
)
from ai_extract.utils.simple_apall import _parse_b_sample_regions


def test_parse_b_sample_list():
    assert _parse_b_sample_regions([-15.0, -10.0, 10.0, 15.0]) == [(-15.0, -10.0), (10.0, 15.0)]


def test_galaxy_trace_marked_tough():
    row = pd.Series(
        {
            "scenario": "galaxy_trace_candidate",
            "sn_gal_ratio": 0.05,
            "sn_pos": 80.0,
            "gal_pos": 90.0,
            "sky_ratio": 1.0,
            "trace_b_c": 0.0,
            "trace_b_d": 0.0,
            "trace_r_c": 0.0,
            "trace_r_d": 0.0,
        }
    )
    lab = annotate_labels_df(pd.DataFrame([row]), ToughExampleCriteria(min_score=2.0))
    assert bool(lab.iloc[0]["tough"])


def test_tough_indices_subset():
    lab = pd.DataFrame(
        [
            {
                "scenario": "galaxy_trace_candidate",
                "sn_gal_ratio": 0.04,
                "sn_pos": 80,
                "gal_pos": 92,
                "sky_ratio": 5.0,
                "trace_b_c": 1.0,
                "trace_b_d": 1.0,
                "trace_r_c": 1.0,
                "trace_r_d": 1.0,
            },
            {
                "scenario": "sn_dominated",
                "sn_gal_ratio": 50.0,
                "sn_pos": 80,
                "gal_pos": 80,
                "sky_ratio": 0.1,
                "trace_b_c": 0.0,
                "trace_b_d": 0.0,
                "trace_r_c": 0.0,
                "trace_r_d": 0.0,
            },
        ]
    )
    s = tough_indices_for_dataset(lab, [0, 1])
    assert 0 in s.indices
    assert 1 not in s.indices
