"""Ingest an AMLworld ``*_Trans.csv`` into label-isolated Parquet.

Two outputs, in deliberately separate *directories*:

- ``<dataset>/transactions.parquet`` — everything an MCP tool or the agent may read.
- ``labels/<dataset>/transaction_labels.parquet`` — ``is_laundering``, for
  training and evaluation only.

A sibling directory rather than a subdirectory, so that anything which walks or
globs the dataset directory — a future MCP tool, a notebook, a loader — cannot
reach ground truth by accident. Label-derived statistics (prevalence counts) are
ground truth too, so they are written to the label manifest and never to the
dataset directory (plan section 9).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from aml.datasets import get_dataset
from aml.ids import account_id_expr, normalize_bank_id_expr, transaction_id_expr
from aml.ingestion.schema import TIMESTAMP_FORMAT, TRANSACTION_COLUMNS
from aml.manifest import TransactionIngestReport, sha256_file, write_manifest

#: Agent-visible columns, in output order.
_OUTPUT_COLUMNS = [
    "transaction_id",
    "row_id",
    "timestamp",
    "from_bank",
    "from_account",
    "from_account_id",
    "to_bank",
    "to_account",
    "to_account_id",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_self_transfer",
    "is_cross_currency",
]


def _scan_raw(csv_path: Path) -> pl.LazyFrame:
    """Scan the raw CSV positionally.

    The header repeats ``Account`` for sender and receiver, so the real header
    row is skipped and names are supplied by position.
    """
    return pl.scan_csv(
        csv_path,
        has_header=False,
        skip_rows=1,
        new_columns=list(TRANSACTION_COLUMNS),
        schema_overrides={
            "timestamp": pl.String,
            "from_bank": pl.String,
            "from_account": pl.String,
            "to_bank": pl.String,
            "to_account": pl.String,
            "amount_received": pl.Float64,
            "amount_paid": pl.Float64,
            "is_laundering": pl.Int8,
        },
    )


def _canonicalize(raw: pl.LazyFrame, dataset: str) -> pl.LazyFrame:
    """Add row ids, canonical ids, parsed timestamps and derived flags."""
    return (
        raw.with_row_index("row_id")
        .with_columns(
            row_id=pl.col("row_id").cast(pl.UInt32),
            timestamp=pl.col("timestamp").str.to_datetime(TIMESTAMP_FORMAT, time_unit="us"),
            from_bank=normalize_bank_id_expr("from_bank"),
            to_bank=normalize_bank_id_expr("to_bank"),
        )
        .with_columns(
            transaction_id=transaction_id_expr(dataset, "row_id"),
            from_account_id=account_id_expr("from_bank", "from_account"),
            to_account_id=account_id_expr("to_bank", "to_account"),
            is_self_transfer=(pl.col("from_bank") == pl.col("to_bank"))
            & (pl.col("from_account") == pl.col("to_account")),
            is_cross_currency=pl.col("receiving_currency") != pl.col("payment_currency"),
        )
        # Chronological order is what every point-in-time feature depends on;
        # row_id is the tiebreaker so the ordering is total and reproducible.
        .sort("timestamp", "row_id")
    )


def ingest_transactions(
    raw_dir: Path,
    out_dir: Path,
    dataset: str = "HI-Small",
) -> TransactionIngestReport:
    """Convert one release's transaction CSV to Parquet and split off labels."""
    release = get_dataset(dataset)
    csv_path = Path(raw_dir) / release.transactions_csv
    if not csv_path.exists():
        raise FileNotFoundError(f"transaction file not found: {csv_path}")

    dataset_dir = Path(out_dir) / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = Path(out_dir) / "labels" / dataset
    labels_dir.mkdir(parents=True, exist_ok=True)

    canonical = _canonicalize(_scan_raw(csv_path), dataset)

    transactions_path = dataset_dir / "transactions.parquet"
    labels_path = labels_dir / "transaction_labels.parquet"

    canonical.select(_OUTPUT_COLUMNS).sink_parquet(transactions_path, compression="zstd")
    canonical.select("transaction_id", "is_laundering").sink_parquet(
        labels_path, compression="zstd"
    )

    stats = (
        pl.scan_parquet(transactions_path)
        .select(
            row_count=pl.len(),
            timestamp_min=pl.col("timestamp").min(),
            timestamp_max=pl.col("timestamp").max(),
        )
        .collect()
    )
    positive_count = int(
        pl.scan_parquet(labels_path).select(pl.col("is_laundering").sum()).collect().item()
    )

    report = TransactionIngestReport(
        dataset=dataset,
        source_path=str(csv_path),
        source_bytes=csv_path.stat().st_size,
        source_sha256=sha256_file(csv_path),
        row_count=int(stats["row_count"].item()),
        positive_count=positive_count,
        timestamp_min=stats["timestamp_min"].item(),
        timestamp_max=stats["timestamp_max"].item(),
        transactions_path=str(transactions_path),
        labels_path=str(labels_path),
        ingested_at=datetime.now(UTC),
    )
    # The dataset manifest is agent-safe: it records provenance and volumes but
    # no label-derived figure. Prevalence lives with the labels.
    write_manifest(
        report, dataset_dir / "transactions_manifest.json", exclude=("positive_count",)
    )
    write_manifest(report, labels_dir / "labels_manifest.json")
    return report
