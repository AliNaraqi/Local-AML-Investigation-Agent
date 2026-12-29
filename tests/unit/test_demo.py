"""The fixture demo release."""

from pathlib import Path

import polars as pl

from aml.demo import generate_demo_release
from aml.features.build import build_features
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.patterns import ingest_patterns
from aml.ingestion.transactions import ingest_transactions
from aml.splits import assign_splits, compute_split_boundaries
from aml.validate import run_validations


def test_the_demo_release_ingests_through_the_normal_pipeline(tmp_path: Path):
    """The point of the demo: the real commands work against it unchanged."""
    raw = generate_demo_release(tmp_path / "raw", transactions=2_000, accounts=120)
    out = tmp_path / "processed"

    tx = ingest_transactions(raw, out, dataset="HI-Small")
    assert tx.row_count == 2_000
    assert tx.positive_count > 0

    accounts = ingest_accounts(raw, out, dataset="HI-Small")
    assert accounts.row_count == 120

    patterns = ingest_patterns(raw, out, dataset="HI-Small")
    assert patterns.attempt_count == 1
    assert patterns.unmatched_count == 0


def test_the_demo_release_passes_every_validation_check(tmp_path: Path):
    raw = generate_demo_release(tmp_path / "raw", transactions=2_000, accounts=120)
    out = tmp_path / "processed"
    ingest_transactions(raw, out, dataset="HI-Small")
    ingest_accounts(raw, out, dataset="HI-Small")

    report = run_validations(out / "HI-Small")
    assert report.passed, [c.name for c in report.failures]


def test_the_demo_release_supports_features_and_splits(tmp_path: Path):
    raw = generate_demo_release(tmp_path / "raw", transactions=2_000, accounts=120)
    out = tmp_path / "processed"
    ingest_transactions(raw, out, dataset="HI-Small")
    ingest_accounts(raw, out, dataset="HI-Small")
    dataset_dir = out / "HI-Small"
    build_features(dataset_dir)

    transactions = pl.read_parquet(dataset_dir / "transactions.parquet")
    boundaries = compute_split_boundaries(transactions)
    splits = assign_splits(transactions.select("transaction_id", "timestamp"), boundaries)
    assert set(splits["split"].unique()) == {"train", "validation", "test"}


def test_every_split_holds_both_classes(tmp_path: Path):
    """A split with no positives cannot be thresholded or evaluated."""
    raw = generate_demo_release(tmp_path / "raw", transactions=6_000, accounts=300)
    out = tmp_path / "processed"
    ingest_transactions(raw, out, dataset="HI-Small")
    dataset_dir = out / "HI-Small"

    transactions = pl.read_parquet(dataset_dir / "transactions.parquet")
    boundaries = compute_split_boundaries(transactions)
    splits = assign_splits(transactions.select("transaction_id", "timestamp"), boundaries)
    labels = pl.read_parquet(out / "labels" / "HI-Small" / "transaction_labels.parquet")
    joined = splits.join(labels, on="transaction_id")
    for split in ("train", "validation", "test"):
        positives = joined.filter(
            (pl.col("split") == split) & (pl.col("is_laundering") == 1)
        ).height
        assert positives > 0, f"{split} has no positives"


def test_the_generated_release_is_reproducible(tmp_path: Path):
    first = generate_demo_release(tmp_path / "a", transactions=500, accounts=60, seed=3)
    second = generate_demo_release(tmp_path / "b", transactions=500, accounts=60, seed=3)
    assert (first / "HI-Small_Trans.csv").read_text() == (
        second / "HI-Small_Trans.csv"
    ).read_text()


def test_the_release_reproduces_the_real_header_quirk(tmp_path: Path):
    """Duplicate "Account" column — the trap the real file sets."""
    raw = generate_demo_release(tmp_path / "raw", transactions=100, accounts=20)
    header = (raw / "HI-Small_Trans.csv").read_text().splitlines()[0]
    assert header.count("Account") == 2


def test_the_laundering_count_is_planted_not_left_to_chance(tmp_path: Path):
    """Relying on random ring collisions gave 3 positives in 3,000 rows and a
    test split with none — which no threshold can be chosen on.
    """
    raw = generate_demo_release(
        tmp_path / "raw", transactions=3_000, accounts=150, laundering_rate=0.02
    )
    lines = (raw / "HI-Small_Trans.csv").read_text().splitlines()[1:]
    positives = sum(1 for line in lines if line.endswith(",1"))
    assert positives == 60  # 2% of 3,000, exactly


def test_a_small_release_still_fills_every_split(tmp_path: Path):
    """The configuration the offline check uses."""
    raw = generate_demo_release(tmp_path / "raw", transactions=3_000, accounts=150)
    out = tmp_path / "processed"
    ingest_transactions(raw, out, dataset="HI-Small")
    dataset_dir = out / "HI-Small"

    transactions = pl.read_parquet(dataset_dir / "transactions.parquet")
    boundaries = compute_split_boundaries(transactions)
    splits = assign_splits(transactions.select("transaction_id", "timestamp"), boundaries)
    labels = pl.read_parquet(out / "labels" / "HI-Small" / "transaction_labels.parquet")
    joined = splits.join(labels, on="transaction_id")
    for split in ("train", "validation", "test"):
        positives = joined.filter(
            (pl.col("split") == split) & (pl.col("is_laundering") == 1)
        ).height
        assert positives > 0, f"{split} has no positives"
