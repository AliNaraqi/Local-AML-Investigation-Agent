"""Detection metrics. Hand-computed expectations, no library round-trips."""

import numpy as np
import pytest

from aml.detection.metrics import (
    ThresholdMetrics,
    confusion_at_threshold,
    evaluate_scores,
    precision_at_k,
)


def test_confusion_counts_match_a_hand_worked_example():
    y = np.array([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.4, 0.8, 0.2, 0.1, 0.05])
    c = confusion_at_threshold(y, scores, threshold=0.5)
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 1, 1, 3)


def test_threshold_is_inclusive_at_the_boundary():
    """A score exactly at the threshold counts as flagged."""
    y = np.array([1, 0])
    scores = np.array([0.5, 0.5])
    c = confusion_at_threshold(y, scores, threshold=0.5)
    assert (c.tp, c.fp) == (1, 1)


def test_precision_recall_f1_from_the_confusion_matrix():
    m = ThresholdMetrics.from_confusion(tp=1, fp=1, fn=1, tn=3, threshold=0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.false_positive_rate == pytest.approx(0.25)


def test_metrics_are_zero_not_nan_when_nothing_is_flagged():
    """A threshold above every score must not produce a division by zero."""
    m = ThresholdMetrics.from_confusion(tp=0, fp=0, fn=5, tn=95, threshold=1.0)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0


def test_precision_at_k_looks_only_at_the_top_k_scores():
    y = np.array([1, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert precision_at_k(y, scores, k=1) == pytest.approx(1.0)
    assert precision_at_k(y, scores, k=2) == pytest.approx(0.5)
    assert precision_at_k(y, scores, k=3) == pytest.approx(2 / 3)


def test_precision_at_k_caps_k_at_the_population_size():
    y = np.array([1, 0])
    scores = np.array([0.9, 0.1])
    assert precision_at_k(y, scores, k=100) == pytest.approx(0.5)


def test_evaluate_scores_reports_prevalence_and_ranking_metrics():
    rng = np.random.default_rng(0)
    y = np.zeros(1000, dtype=np.int8)
    y[:50] = 1
    # Scores correlated with the label, so ranking metrics beat chance.
    scores = np.where(y == 1, rng.uniform(0.5, 1.0, 1000), rng.uniform(0.0, 0.6, 1000))

    result = evaluate_scores(y, scores, threshold=0.5, k_values=(50, 100))
    assert result.n_rows == 1000
    assert result.positive_count == 50
    assert result.positive_rate == pytest.approx(0.05)
    assert 0.5 < result.roc_auc <= 1.0
    assert result.average_precision > 0.05
    assert result.at_threshold.threshold == 0.5
    assert result.precision_at_k[50] > 0.05


def test_evaluate_scores_refuses_a_single_class():
    """ROC-AUC is undefined with no positives; silently returning 0.5 would lie."""
    y = np.zeros(10, dtype=np.int8)
    with pytest.raises(ValueError, match="both classes"):
        evaluate_scores(y, np.linspace(0, 1, 10), threshold=0.5)


def test_evaluate_scores_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length"):
        evaluate_scores(np.array([1, 0]), np.array([0.5]), threshold=0.5)


def test_perfect_separation_gives_perfect_metrics():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    result = evaluate_scores(y, scores, threshold=0.5)
    assert result.roc_auc == pytest.approx(1.0)
    assert result.at_threshold.f1 == pytest.approx(1.0)
    assert result.at_threshold.false_positive_rate == pytest.approx(0.0)
