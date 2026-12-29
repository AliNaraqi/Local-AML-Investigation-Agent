"""Transaction ingestion: positional parsing, derived ids, label isolation."""

from pathlib import Path

import polars as pl
import pytest

from aml.ingestion.transactions import ingest_transactions


@pytest.fixture
def ingested(raw_dir: Path, out_dir: Path):
    report = ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    return report, out_dir


def test_writes_transactions_and_labels_to_separate_directories(ingested):
    """Review finding 2: labels under the dataset directory are reachable by
    anything that globs it. They belong in a sibling, like the pattern file.
    """
    report, out = ingested
    assert (out / "HI-Small" / "transactions.parquet").exists()
    labels = Path(report.labels_path)
    assert labels.exists()
    assert "labels" in labels.parts
    assert not (out / "HI-Small" / "labels").exists()


def test_the_dataset_directory_holds_nothing_label_derived(ingested):
    """No count, rate or file under the agent-visible directory may come from
    the label column — a prevalence figure is ground truth too.
    """
    import json

    _, out = ingested
    dataset_dir = out / "HI-Small"
    names = [p.name for p in dataset_dir.rglob("*")]
    assert not any("label" in n.lower() or "launder" in n.lower() for n in names)

    manifest = json.loads((dataset_dir / "transactions_manifest.json").read_text())
    assert not any(
        k for k in manifest if "positive" in k.lower() or "launder" in k.lower()
    )


def test_transaction_table_carries_no_label_column(ingested):
    """Label isolation (plan section 9) is a schema guarantee, not a convention."""
    _, out = ingested
    cols = pl.read_parquet(out / "HI-Small" / "transactions.parquet").columns
    assert "is_laundering" not in cols
    assert not any("launder" in c.lower() for c in cols)


def test_duplicate_account_header_is_parsed_positionally(ingested):
    """Columns 2 and 4 are both named "Account"; sender must not shadow receiver."""
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet").sort("row_id")
    assert df["from_account"].to_list()[1] == "8000F4580"
    assert df["to_account"].to_list()[1] == "8000F5340"


def test_bank_ids_are_normalized_from_zero_padded_source(ingested):
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet").sort("row_id")
    assert df["from_bank"].to_list() == [10, 3208, 21174, 21174, 513]
    assert df["to_bank"].to_list() == [10, 1, 12, 20, 24856]


def test_account_ids_are_bank_scoped(ingested):
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet").sort("row_id")
    assert df["from_account_id"][1] == "3208:8000F4580"
    assert df["to_account_id"][1] == "1:8000F5340"


def test_rows_are_sorted_chronologically_with_stable_row_ids(ingested):
    """Sorting reorders rows; row_id stays bound to the source line."""
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet")
    ts = df["timestamp"].to_list()
    assert ts == sorted(ts)
    # Source line 3 (row_id 3) is the latest timestamp and must sort last.
    assert df["row_id"].to_list()[-1] == 3


def test_timestamps_are_parsed_not_strings(ingested):
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet")
    assert df["timestamp"].dtype == pl.Datetime("us")
    assert str(df["timestamp"].min()) == "2022-09-01 00:06:00"


def test_derived_flags_mark_self_transfers_and_fx(ingested):
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet").sort("row_id")
    assert df["is_self_transfer"].to_list() == [True, False, False, False, False]
    assert df["is_cross_currency"].to_list() == [False, False, False, True, False]


def test_labels_join_back_one_to_one(ingested):
    _, out = ingested
    tx = pl.read_parquet(out / "HI-Small" / "transactions.parquet")
    labels = pl.read_parquet(out / "labels" / "HI-Small" / "transaction_labels.parquet")
    assert labels.height == tx.height
    assert set(labels["transaction_id"]) == set(tx["transaction_id"])
    assert labels["is_laundering"].sum() == 2


def test_report_records_counts_and_source_checksum(ingested):
    report, _ = ingested
    assert report.row_count == 5
    assert report.positive_count == 2
    assert report.dataset == "HI-Small"
    assert len(report.source_sha256) == 64
    assert report.timestamp_min.isoformat() == "2022-09-01T00:06:00"
    assert report.timestamp_max.isoformat() == "2022-09-02T09:14:00"


def test_transaction_ids_are_unique(ingested):
    _, out = ingested
    df = pl.read_parquet(out / "HI-Small" / "transactions.parquet")
    assert df["transaction_id"].n_unique() == df.height
