"""Accounts ingestion."""

from pathlib import Path

import polars as pl
import pytest

from aml.ingestion.accounts import ingest_accounts


@pytest.fixture
def ingested(raw_dir: Path, out_dir: Path):
    return ingest_accounts(raw_dir, out_dir, dataset="HI-Small"), out_dir


def test_writes_accounts_parquet(ingested):
    _, out = ingested
    assert (out / "HI-Small" / "accounts.parquet").exists()


def test_account_id_is_unique_primary_key(ingested):
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "accounts.parquet")
    assert df["account_id"].n_unique() == df.height


def test_account_id_matches_transaction_side_format(ingested):
    """Must be byte-identical to the ids built in transactions.py or joins fail."""
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "accounts.parquet")
    assert "10:8000EBD30" in set(df["account_id"])
    assert "21174:800737690" in set(df["account_id"])


def test_report_counts_banks_and_entities(ingested):
    report, _ = ingested
    assert report.row_count == 8
    assert report.distinct_account_numbers == 8
    assert report.bank_count == 8
    assert report.entity_count == 8
