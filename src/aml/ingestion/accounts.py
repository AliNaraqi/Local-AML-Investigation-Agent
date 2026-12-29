"""Ingest an AMLworld ``*_accounts.csv`` into Parquet.

Account numbers repeat across banks, so the primary key is the same
``{bank_id}:{account_number}`` used on both sides of a transaction.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from aml.datasets import get_dataset
from aml.ids import account_id_expr, normalize_bank_id_expr
from aml.ingestion.schema import ACCOUNT_COLUMNS
from aml.manifest import AccountIngestReport, sha256_file, write_manifest

_OUTPUT_COLUMNS = [
    "account_id",
    "bank_id",
    "account_number",
    "bank_name",
    "entity_id",
    "entity_name",
]


def ingest_accounts(
    raw_dir: Path,
    out_dir: Path,
    dataset: str = "HI-Small",
) -> AccountIngestReport:
    """Convert one release's accounts CSV to Parquet keyed by ``account_id``."""
    release = get_dataset(dataset)
    csv_path = Path(raw_dir) / release.accounts_csv
    if not csv_path.exists():
        raise FileNotFoundError(f"accounts file not found: {csv_path}")

    dataset_dir = Path(out_dir) / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    accounts_path = dataset_dir / "accounts.parquet"

    frame = (
        pl.scan_csv(
            csv_path,
            has_header=False,
            skip_rows=1,
            new_columns=list(ACCOUNT_COLUMNS),
            schema_overrides=dict.fromkeys(ACCOUNT_COLUMNS, pl.String),
        )
        .with_columns(bank_id=normalize_bank_id_expr("bank_id"))
        .with_columns(account_id=account_id_expr("bank_id", "account_number"))
        .select(_OUTPUT_COLUMNS)
        .sort("account_id")
    )
    frame.sink_parquet(accounts_path, compression="zstd")

    stats = (
        pl.scan_parquet(accounts_path)
        .select(
            row_count=pl.len(),
            distinct_account_numbers=pl.col("account_number").n_unique(),
            bank_count=pl.col("bank_id").n_unique(),
            entity_count=pl.col("entity_id").n_unique(),
        )
        .collect()
    )

    report = AccountIngestReport(
        dataset=dataset,
        source_path=str(csv_path),
        source_bytes=csv_path.stat().st_size,
        source_sha256=sha256_file(csv_path),
        row_count=int(stats["row_count"].item()),
        distinct_account_numbers=int(stats["distinct_account_numbers"].item()),
        bank_count=int(stats["bank_count"].item()),
        entity_count=int(stats["entity_count"].item()),
        accounts_path=str(accounts_path),
        ingested_at=datetime.now(UTC),
    )
    write_manifest(report, dataset_dir / "accounts_manifest.json")
    return report
