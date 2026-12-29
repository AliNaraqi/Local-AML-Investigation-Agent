"""Descriptive profile of an ingested release.

Amount statistics are reported **per currency**. The release mixes 15
currencies with no conversion table, so a single pooled total would be a
meaningless number that later analysis might quote as fact.

Prevalence is label-derived, so it is returned in the profile object but the
caller writing a file into the agent-visible dataset directory must exclude it
(see :data:`LABEL_DERIVED_FIELDS`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from aml import paths

_SECONDS_PER_DAY = 86_400

#: Profile fields computed from the label table. Never written into the
#: agent-visible dataset directory.
LABEL_DERIVED_FIELDS = ("positive_count", "positive_rate")


@dataclass(frozen=True)
class DatasetProfile:
    """Volumes, prevalence and distributional summary for one release."""

    dataset_dir: str
    transaction_count: int
    account_count: int
    transacting_account_count: int
    bank_count: int
    positive_count: int
    positive_rate: float
    timestamp_min: str
    timestamp_max: str
    span_days: float
    self_transfer_count: int
    cross_currency_count: int
    payment_format_counts: dict[str, int] = field(default_factory=dict)
    payment_currency_counts: dict[str, int] = field(default_factory=dict)
    amount_by_currency: dict[str, dict[str, float]] = field(default_factory=dict)


def _value_counts(tx: pl.LazyFrame, column: str) -> dict[str, int]:
    rows = (
        tx.group_by(column)
        .agg(pl.len().alias("n"))
        .sort("n", descending=True)
        .collect()
        .iter_rows()
    )
    return {str(k): int(v) for k, v in rows}


def _amount_stats_by_currency(tx: pl.LazyFrame) -> dict[str, dict[str, float]]:
    stats = (
        tx.group_by("payment_currency")
        .agg(
            pl.len().alias("count"),
            pl.col("amount_paid").min().alias("min"),
            pl.col("amount_paid").median().alias("median"),
            pl.col("amount_paid").quantile(0.99).alias("p99"),
            pl.col("amount_paid").max().alias("max"),
            pl.col("amount_paid").sum().alias("total"),
        )
        .sort("count", descending=True)
        .collect()
    )
    return {
        row["payment_currency"]: {
            "count": int(row["count"]),
            "min": float(row["min"]),
            "median": float(row["median"]),
            "p99": float(row["p99"]),
            "max": float(row["max"]),
            "total": float(row["total"]),
        }
        for row in stats.iter_rows(named=True)
    }


def profile_dataset(dataset_dir: Path) -> DatasetProfile:
    """Summarise an ingested dataset directory."""
    dataset_dir = Path(dataset_dir)
    tx = pl.scan_parquet(dataset_dir / "transactions.parquet")

    core = tx.select(
        transaction_count=pl.len(),
        timestamp_min=pl.col("timestamp").min(),
        timestamp_max=pl.col("timestamp").max(),
        self_transfer_count=pl.col("is_self_transfer").sum(),
        cross_currency_count=pl.col("is_cross_currency").sum(),
    ).collect()

    transacting = int(
        pl.concat(
            [
                tx.select(account_id=pl.col("from_account_id")),
                tx.select(account_id=pl.col("to_account_id")),
            ]
        )
        .select(pl.col("account_id").n_unique())
        .collect()
        .item()
    )

    account_count = bank_count = 0
    accounts_path = dataset_dir / "accounts.parquet"
    if accounts_path.exists():
        acct = (
            pl.scan_parquet(accounts_path)
            .select(n=pl.len(), banks=pl.col("bank_id").n_unique())
            .collect()
        )
        account_count = int(acct["n"].item())
        bank_count = int(acct["banks"].item())

    positive_count = 0
    labels_file = paths.labels_path(dataset_dir)
    if labels_file.exists():
        positive_count = int(
            pl.scan_parquet(labels_file).select(pl.col("is_laundering").sum()).collect().item()
        )

    n = int(core["transaction_count"].item())
    ts_min, ts_max = core["timestamp_min"].item(), core["timestamp_max"].item()

    return DatasetProfile(
        dataset_dir=str(dataset_dir),
        transaction_count=n,
        account_count=account_count,
        transacting_account_count=transacting,
        bank_count=bank_count,
        positive_count=positive_count,
        positive_rate=positive_count / n if n else 0.0,
        timestamp_min=ts_min.isoformat(),
        timestamp_max=ts_max.isoformat(),
        span_days=(ts_max - ts_min).total_seconds() / _SECONDS_PER_DAY,
        self_transfer_count=int(core["self_transfer_count"].item()),
        cross_currency_count=int(core["cross_currency_count"].item()),
        payment_format_counts=_value_counts(tx, "payment_format"),
        payment_currency_counts=_value_counts(tx, "payment_currency"),
        amount_by_currency=_amount_stats_by_currency(tx),
    )
