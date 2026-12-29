"""Assembling the per-transaction feature table."""

import math
from pathlib import Path

import polars as pl
import pytest

from aml.features.build import build_features
from aml.features.point_in_time import FEATURE_COLUMNS
from aml.ingestion.transactions import ingest_transactions


@pytest.fixture
def built(raw_dir: Path, out_dir: Path):
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    report = build_features(out_dir / "HI-Small")
    return report, pl.read_parquet(report.features_path)


def test_one_row_per_transaction(built):
    report, df = built
    assert df.height == 5
    assert report.row_count == 5
    assert df["transaction_id"].n_unique() == 5


def test_both_sides_are_present_and_prefixed(built):
    _, df = built
    for feature in FEATURE_COLUMNS:
        assert f"from_{feature}" in df.columns
        assert f"to_{feature}" in df.columns


def test_carries_no_label_or_typology_column(built):
    _, df = built
    assert not any(
        marker in c.lower() for c in df.columns for marker in ("launder", "label", "pattern")
    )


def test_intrinsic_features_are_derived_from_the_transaction_itself(built):
    _, df = built
    row = df.filter(pl.col("row_id") == 0).to_dicts()[0]
    assert row["amount_paid_log"] == pytest.approx(math.log1p(3697.34))
    assert row["hour_of_day"] == 0
    assert row["day_of_week"] == 4  # 2022-09-01 was a Thursday
    assert row["is_self_transfer"] is True


def test_senders_history_is_attributed_to_the_sending_side(built):
    """Account 21174:800737690 sends at 00:06 then again the next day."""
    _, df = built
    second = df.filter(pl.col("row_id") == 3).to_dicts()[0]
    assert second["from_prior_sent_count"] == 1
    assert second["from_prior_event_count"] == 1
    assert second["to_prior_event_count"] == 0


def test_first_transaction_of_every_account_has_empty_history(built):
    _, df = built
    first = df.filter(pl.col("row_id") == 2).to_dicts()[0]
    assert first["from_prior_event_count"] == 0
    assert first["from_seconds_since_prior_event"] is None


def test_feature_rows_stay_in_chronological_order(built):
    _, df = built
    assert df["timestamp"].to_list() == sorted(df["timestamp"].to_list())


def test_report_records_the_feature_names_it_wrote(built):
    report, df = built
    assert set(report.feature_names) <= set(df.columns)
    assert "from_prior_event_count" in report.feature_names
    assert "transaction_id" not in report.feature_names
