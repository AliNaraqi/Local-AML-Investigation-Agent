"""Threshold selection. Chosen on validation, then frozen for test."""

import numpy as np
import pytest

from aml.detection.threshold import ThresholdSweep, select_threshold


def test_picks_the_threshold_that_maximizes_f1():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.65, 0.2, 0.1, 0.05, 0.01])
    chosen = select_threshold(y, scores, objective="f1")
    # Flagging the top three is perfect; including 0.65 adds a false positive.
    assert 0.65 < chosen.threshold <= 0.7
    assert chosen.metrics.f1 == pytest.approx(1.0)


def test_returns_the_full_sweep_for_inspection():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.6, 0.4, 0.1])
    sweep = select_threshold(y, scores, objective="f1")
    assert isinstance(sweep, ThresholdSweep)
    assert len(sweep.candidates) > 1
    assert all(0.0 <= c.threshold <= 1.0 for c in sweep.candidates)


def test_can_target_a_minimum_precision_instead():
    """An alert queue is often constrained by precision, not F1."""
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.95, 0.9, 0.5, 0.85, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01])
    chosen = select_threshold(y, scores, objective="recall_at_precision", min_precision=1.0)
    assert chosen.metrics.precision == pytest.approx(1.0)
    assert chosen.metrics.recall > 0


def test_precision_target_falls_back_to_best_precision_when_unreachable():
    y = np.array([1, 0, 0, 0])
    scores = np.array([0.4, 0.9, 0.8, 0.7])
    chosen = select_threshold(y, scores, objective="recall_at_precision", min_precision=0.99)
    assert chosen.unreachable is True
    assert chosen.metrics.precision < 0.99


def test_caps_alerts_per_day_when_a_budget_is_given():
    """Operational reality: an analyst team has finite capacity."""
    y = np.zeros(1000, dtype=np.int8)
    y[:20] = 1
    scores = np.linspace(1.0, 0.0, 1000)
    chosen = select_threshold(y, scores, objective="f1", max_flagged=50)
    assert chosen.metrics.flagged <= 50


def test_rejects_an_unknown_objective():
    with pytest.raises(ValueError, match="objective"):
        select_threshold(np.array([1, 0]), np.array([0.9, 0.1]), objective="accuracy")


def test_rejects_a_validation_split_with_no_positives():
    with pytest.raises(ValueError, match="positives"):
        select_threshold(np.zeros(5, dtype=np.int8), np.linspace(0, 1, 5), objective="f1")


def test_sweep_is_deterministic():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.1).astype(np.int8)
    scores = rng.random(500)
    first = select_threshold(y, scores, objective="f1")
    second = select_threshold(y, scores, objective="f1")
    assert first.threshold == second.threshold
