"""Stage 3 aptrace validation metric helpers."""
from __future__ import annotations

from ai_extract.train_stage3_spectrum import spine_residual_stats, stage3_checkpoint_score


def test_spine_residual_stats_median_and_unstable():
    stats = spine_residual_stats([0.5, 1.0, 1.5, 2.0])
    assert stats["n"] == 4.0
    assert stats["median"] == 1.25
    assert stats["n_unstable"] == 0.0


def test_spine_residual_stats_filters_invalid():
    stats = spine_residual_stats([0.5, 1e6, 2.0])
    assert stats["n"] == 2.0
    assert stats["n_unstable"] == 1.0


def test_spine_residual_stats_all_invalid():
    stats = spine_residual_stats([1e6, 1e6])
    assert stats["n"] == 0.0
    assert stats["n_unstable"] == 2.0
    assert stats["median"] == 1e6


def test_stage3_checkpoint_score_composite_adds_unstable_penalty():
    stats = {"median": 1.0, "p90": 2.0, "n_unstable": 4.0}
    assert stage3_checkpoint_score(stats, metric="median") == 1.0
    assert stage3_checkpoint_score(stats, metric="p90") == 2.0
    assert stage3_checkpoint_score(stats, metric="composite", unstable_weight=0.5) == 3.0
