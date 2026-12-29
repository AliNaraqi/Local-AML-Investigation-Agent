"""Post-ingestion validation checks."""

from pathlib import Path

import polars as pl
import pytest

from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.validate import ValidationError, run_validations


@pytest.fixture
def dataset_dir(raw_dir: Path, out_dir: Path) -> Path:
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    return out_dir / "HI-Small"


def test_clean_fixture_passes_every_check(dataset_dir: Path):
    report = run_validations(dataset_dir)
    assert report.passed, [c.name for c in report.checks if not c.passed]
    assert len(report.checks) >= 7


def test_detects_a_label_column_leaking_into_the_agent_table(dataset_dir: Path):
    """The single most damaging failure: a label reachable by an MCP tool."""
    tx_path = dataset_dir / "transactions.parquet"
    leaked = pl.read_parquet(tx_path).with_columns(is_laundering=pl.lit(0, dtype=pl.Int8))
    leaked.write_parquet(tx_path)

    report = run_validations(dataset_dir)
    assert not report.passed
    failed = {c.name for c in report.checks if not c.passed}
    assert "no_label_columns_in_transactions" in failed


def test_detects_a_duplicate_transaction_id(dataset_dir: Path):
    tx_path = dataset_dir / "transactions.parquet"
    df = pl.read_parquet(tx_path)
    pl.concat([df, df.head(1)]).write_parquet(tx_path)

    report = run_validations(dataset_dir)
    assert "unique_transaction_ids" in {c.name for c in report.checks if not c.passed}


def test_detects_transactions_whose_accounts_are_missing_from_the_registry(
    dataset_dir: Path,
):
    accounts_path = dataset_dir / "accounts.parquet"
    df = pl.read_parquet(accounts_path)
    df.filter(pl.col("account_id") != "21174:800737690").write_parquet(accounts_path)

    report = run_validations(dataset_dir)
    check = next(c for c in report.checks if c.name == "accounts_cover_transactions")
    assert not check.passed
    assert "21174:800737690" in check.detail


def test_detects_a_non_chronological_transaction_table(dataset_dir: Path):
    tx_path = dataset_dir / "transactions.parquet"
    pl.read_parquet(tx_path).reverse().write_parquet(tx_path)

    report = run_validations(dataset_dir)
    assert "chronological_order" in {c.name for c in report.checks if not c.passed}


def test_strict_mode_raises_instead_of_reporting(dataset_dir: Path):
    tx_path = dataset_dir / "transactions.parquet"
    pl.read_parquet(tx_path).reverse().write_parquet(tx_path)

    with pytest.raises(ValidationError, match="chronological_order"):
        run_validations(dataset_dir, strict=True)


# --- regressions from the Phase 1 whole-branch review -----------------------


def test_an_unexpected_column_in_transactions_fails_even_with_an_innocent_name(
    dataset_dir: Path,
):
    """Review finding 6: a four-substring denylist is defeated by `typology`,
    `illicit` or `sar_flag`. The transaction table has a fixed schema, so the
    check is an allowlist: anything not in it fails, whatever it is called.
    """
    tx_path = dataset_dir / "transactions.parquet"
    pl.read_parquet(tx_path).with_columns(typology=pl.lit("FAN-OUT")).write_parquet(tx_path)

    report = run_validations(dataset_dir)
    assert not report.passed
    failed = {c.name for c in report.checks if not c.passed}
    assert "transaction_schema" in failed
    check = next(c for c in report.checks if c.name == "transaction_schema")
    assert "typology" in check.detail


def test_the_feature_table_is_checked_for_leaked_columns(
    raw_dir: Path, dataset_dir: Path
):
    """The feature table is what a model and a notebook actually read, so it
    needs the same guard as the transaction table.
    """
    from aml.features.build import build_features

    build_features(dataset_dir)
    report = run_validations(dataset_dir)
    assert "no_label_columns_in_features" in {c.name for c in report.checks}
    assert report.passed, [c.name for c in report.failures]

    features_path = dataset_dir / "features.parquet"
    pl.read_parquet(features_path).with_columns(
        illicit_flag=pl.lit(0, dtype=pl.Int8)
    ).write_parquet(features_path)

    report = run_validations(dataset_dir)
    assert "no_label_columns_in_features" in {c.name for c in report.failures and report.checks}
    assert not report.passed


def test_detects_labels_or_patterns_written_into_the_dataset_directory(
    dataset_dir: Path,
):
    """A stray ground-truth file beside the agent-visible tables is a finding
    even if no column leaked.
    """
    (dataset_dir / "transaction_labels.parquet").write_text("not really parquet")
    report = run_validations(dataset_dir)
    assert "no_ground_truth_files_in_dataset_dir" in {c.name for c in report.failures}
