"""Assemble the per-transaction feature table.

History features are computed once over the account-event view, then joined
back onto each transaction twice: the sending account's history under a
``from_`` prefix and the receiving account's under ``to_``.

The output deliberately contains no label and no typology column, so it can be
handed to a model, a notebook or an MCP tool without a separate scrub step.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from aml.features.events import build_account_events
from aml.features.point_in_time import FEATURE_COLUMNS, add_point_in_time_features
from aml.manifest import write_manifest

#: Columns copied straight from the transaction, for joining and auditing.
_IDENTITY_COLUMNS = [
    "transaction_id",
    "row_id",
    "timestamp",
    "from_account_id",
    "to_account_id",
]

#: Features derivable from a single transaction with no history at all.
_INTRINSIC_COLUMNS = [
    "amount_paid",
    "amount_paid_log",
    "amount_received_log",
    "amount_ratio",
    "payment_currency",
    "receiving_currency",
    "payment_format",
    "hour_of_day",
    "day_of_week",
    "is_self_transfer",
    "is_cross_currency",
]


@dataclass(frozen=True)
class FeatureBuildReport:
    """What one feature build produced."""

    dataset_dir: str
    features_path: str
    row_count: int
    feature_names: list[str]
    built_at: datetime


def _intrinsic(transactions: pl.LazyFrame) -> pl.LazyFrame:
    """Transaction-level features that need no account history."""
    return transactions.with_columns(
        amount_paid_log=pl.col("amount_paid").log1p(),
        amount_received_log=pl.col("amount_received").log1p(),
        # Departure from 1.0 is an FX spread or a mismatch worth seeing; the
        # guard keeps a zero-amount row from producing an infinity.
        amount_ratio=pl.when(pl.col("amount_paid") > 0)
        .then(pl.col("amount_received") / pl.col("amount_paid"))
        .otherwise(None),
        hour_of_day=pl.col("timestamp").dt.hour(),
        day_of_week=pl.col("timestamp").dt.weekday(),
    )


def _side_features(events: pl.LazyFrame, direction: str, prefix: str) -> pl.LazyFrame:
    """One side's history features, renamed with its prefix."""
    return events.filter(pl.col("direction") == direction).select(
        "transaction_id",
        *[pl.col(c).alias(f"{prefix}{c}") for c in FEATURE_COLUMNS],
    )


def build_features(dataset_dir: Path, out_name: str = "features.parquet") -> FeatureBuildReport:
    """Build and write the feature table for an ingested dataset directory."""
    dataset_dir = Path(dataset_dir)
    transactions = pl.scan_parquet(dataset_dir / "transactions.parquet")

    events = add_point_in_time_features(build_account_events(transactions))
    sending = _side_features(events, "out", "from_")
    receiving = _side_features(events, "in", "to_")

    features = (
        _intrinsic(transactions)
        .select([*_IDENTITY_COLUMNS, *_INTRINSIC_COLUMNS])
        .join(sending, on="transaction_id", how="left")
        .join(receiving, on="transaction_id", how="left")
        .sort("timestamp", "row_id")
    )

    features_path = dataset_dir / out_name
    features.sink_parquet(features_path, compression="zstd")

    written = pl.scan_parquet(features_path)
    row_count = int(written.select(pl.len()).collect().item())
    feature_names = [
        c for c in written.collect_schema().names() if c not in _IDENTITY_COLUMNS
    ]

    report = FeatureBuildReport(
        dataset_dir=str(dataset_dir),
        features_path=str(features_path),
        row_count=row_count,
        feature_names=feature_names,
        built_at=datetime.now(UTC),
    )
    write_manifest(report, dataset_dir / "features_manifest.json")
    return report
