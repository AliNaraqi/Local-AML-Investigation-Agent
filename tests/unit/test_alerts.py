"""Transaction scores -> account-level alerts, and account-level labels."""

from datetime import datetime

import polars as pl
import pytest

from aml.detection.alerts import (
    aggregate_account_scores,
    derive_account_labels,
    generate_alerts,
)


def _scored() -> pl.DataFrame:
    """Four transactions over two windows involving accounts A, B, C."""
    return pl.DataFrame(
        {
            "transaction_id": ["T0", "T1", "T2", "T3"],
            "timestamp": [
                datetime(2022, 9, 1, 10),
                datetime(2022, 9, 1, 11),
                datetime(2022, 9, 3, 10),
                datetime(2022, 9, 8, 10),
            ],
            "from_account_id": ["A", "A", "B", "A"],
            "to_account_id": ["B", "C", "C", "C"],
            "score": [0.9, 0.2, 0.4, 0.7],
        }
    )


def _labels() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "transaction_id": ["T0", "T1", "T2", "T3"],
            "is_laundering": pl.Series([1, 0, 0, 0], dtype=pl.Int8),
        }
    )


def test_an_account_is_scored_on_both_sides_of_its_transactions():
    """A receiving account is as much a subject of investigation as a sender."""
    agg = aggregate_account_scores(_scored(), window_days=7)
    accounts = set(agg["account_id"])
    assert accounts == {"A", "B", "C"}


def test_max_score_is_the_default_aggregation():
    agg = aggregate_account_scores(_scored(), window_days=7)
    first = agg.filter((pl.col("account_id") == "A") & (pl.col("window_index") == 0))
    assert first["max_score"][0] == pytest.approx(0.9)


def test_windows_partition_time_so_an_account_can_alert_more_than_once():
    agg = aggregate_account_scores(_scored(), window_days=7)
    a_windows = agg.filter(pl.col("account_id") == "A")["window_index"].to_list()
    assert sorted(a_windows) == [0, 1]


def test_window_bounds_are_recorded_for_evidence():
    agg = aggregate_account_scores(_scored(), window_days=7)
    row = agg.filter((pl.col("account_id") == "A") & (pl.col("window_index") == 0)).to_dicts()[0]
    assert row["window_start"] == datetime(2022, 9, 1)
    assert row["window_end"] == datetime(2022, 9, 8)
    assert row["scored_transaction_count"] == 2


def test_the_transaction_count_is_named_for_what_it_actually_counts():
    """It counts transactions the model *scored*, which is a subset of the
    transactions in the window.

    Scores exist only for the split being evaluated, so an alert whose window
    straddles a split boundary covers fewer transactions than the evidence layer
    will find for the same window. On a real HI-Small alert that was 19 against
    23. A bare `transaction_count` invites a report to state both as the same
    quantity and contradict itself.
    """
    agg = aggregate_account_scores(_scored(), window_days=7)
    assert "scored_transaction_count" in agg.columns
    assert "transaction_count" not in agg.columns


def test_triggering_transactions_are_retained(): 
    """An alert without its triggering transaction ids is not investigable."""
    agg = aggregate_account_scores(_scored(), window_days=7)
    row = agg.filter((pl.col("account_id") == "A") & (pl.col("window_index") == 0)).to_dicts()[0]
    assert set(row["transaction_ids"]) == {"T0", "T1"}


def test_top_k_mean_is_available_as_an_alternative_aggregation():
    agg = aggregate_account_scores(_scored(), window_days=7, top_k=2)
    row = agg.filter((pl.col("account_id") == "A") & (pl.col("window_index") == 0)).to_dicts()[0]
    assert row["top_k_mean_score"] == pytest.approx((0.9 + 0.2) / 2)


def test_alerts_are_only_the_accounts_above_the_threshold():
    alerts = generate_alerts(_scored(), threshold=0.5, window_days=7)
    pairs = set(zip(alerts["account_id"], alerts["window_index"], strict=True))
    assert pairs == {("A", 0), ("B", 0), ("A", 1), ("C", 1)}


def test_each_account_window_appears_at_most_once():
    alerts = generate_alerts(_scored(), threshold=0.1, window_days=7)
    assert alerts.select("account_id", "window_index").is_unique().all()


def test_account_label_is_positive_if_any_transaction_in_the_window_is():
    labels = derive_account_labels(_scored(), _labels(), window_days=7)
    first = labels.filter((pl.col("account_id") == "A") & (pl.col("window_index") == 0))
    assert first["is_laundering_account"][0] == 1
    second = labels.filter((pl.col("account_id") == "A") & (pl.col("window_index") == 1))
    assert second["is_laundering_account"][0] == 0


def test_account_label_covers_receivers_too():
    """T0 is A->B and labelled; B must be positive for that window."""
    labels = derive_account_labels(_scored(), _labels(), window_days=7)
    b = labels.filter((pl.col("account_id") == "B") & (pl.col("window_index") == 0))
    assert b["is_laundering_account"][0] == 1


def test_labels_and_alerts_share_the_same_account_window_keys():
    """Account metrics are only meaningful if both sides key identically."""
    agg = aggregate_account_scores(_scored(), window_days=7)
    labels = derive_account_labels(_scored(), _labels(), window_days=7)
    assert set(zip(agg["account_id"], agg["window_index"], strict=True)) == set(
        zip(labels["account_id"], labels["window_index"], strict=True)
    )


def test_rejects_a_non_positive_window():
    with pytest.raises(ValueError, match="window_days"):
        aggregate_account_scores(_scored(), window_days=0)
