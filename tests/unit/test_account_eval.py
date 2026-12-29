"""Account-level selection and evaluation."""

from datetime import datetime, timedelta

import polars as pl
import pytest

from aml.detection.account_eval import (
    AGGREGATIONS,
    evaluate_account_alerts,
    select_account_operating_point,
)


def _scored(seed: int, n: int = 400) -> pl.DataFrame:
    """Accounts whose score tracks whether they launder."""
    import numpy as np

    rng = np.random.default_rng(seed)
    start = datetime(2022, 9, 1)
    laundering = rng.random(n) < 0.1
    return pl.DataFrame(
        {
            "transaction_id": [f"T{seed}_{i}" for i in range(n)],
            "timestamp": [start + timedelta(hours=int(i)) for i in range(n)],
            "from_account_id": [f"A{i % 40}" for i in range(n)],
            "to_account_id": [f"B{i % 25}" for i in range(n)],
            "score": np.where(
                laundering, rng.uniform(0.6, 1.0, n), rng.uniform(0.0, 0.5, n)
            ),
            "_laundering": laundering.astype("int8"),
        }
    )


def _split(seed: int):
    frame = _scored(seed)
    labels = frame.select("transaction_id", is_laundering=pl.col("_laundering"))
    return frame.drop("_laundering"), labels


def test_selects_one_of_the_known_aggregations():
    scored, labels = _split(0)
    aggregation, threshold, candidates = select_account_operating_point(scored, labels)
    assert aggregation in AGGREGATIONS
    assert 0.0 <= threshold <= 1.0
    assert len(candidates) > len(AGGREGATIONS)


def test_respects_an_alerts_per_day_budget():
    scored, labels = _split(0)
    _, _, _ = select_account_operating_point(scored, labels)
    evaluation = evaluate_account_alerts(scored, scored, labels, max_alerts_per_day=2.0)
    assert evaluation.validation["alerts_per_day"] <= 2.0


def test_test_metrics_use_the_threshold_chosen_on_validation():
    validation, validation_labels = _split(1)
    test, test_labels = _split(2)
    labels = pl.concat([validation_labels, test_labels])

    evaluation = evaluate_account_alerts(validation, test, labels)
    assert evaluation.test["threshold"] == evaluation.selected_threshold
    assert evaluation.validation["threshold"] == evaluation.selected_threshold
    assert evaluation.test["aggregation"] == evaluation.selected_aggregation


def test_reports_account_windows_and_positives_separately():
    scored, labels = _split(0)
    evaluation = evaluate_account_alerts(scored, scored, labels)
    assert evaluation.test["account_windows"] > 0
    assert evaluation.test["positive_account_windows"] > 0
    # Account-level counts are a different population from transactions.
    assert evaluation.test["account_windows"] != scored.height


def test_finds_a_usable_operating_point_on_a_separable_problem():
    scored, labels = _split(0)
    evaluation = evaluate_account_alerts(scored, scored, labels)
    assert evaluation.validation["metrics"]["f1"] > 0.5


def test_alerts_per_day_is_normalised_by_the_observed_window():
    scored, labels = _split(0)
    evaluation = evaluate_account_alerts(scored, scored, labels)
    flagged = evaluation.test["metrics"]["flagged"]
    assert evaluation.test["alerts_per_day"] == pytest.approx(
        flagged / (scored["timestamp"].max() - scored["timestamp"].min()).total_seconds()
        * 86_400,
        rel=1e-6,
    )
