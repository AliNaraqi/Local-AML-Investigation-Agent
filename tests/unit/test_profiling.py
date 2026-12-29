"""Dataset profiling."""

from pathlib import Path

import pytest

from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.profiling import profile_dataset


@pytest.fixture
def dataset_dir(raw_dir: Path, out_dir: Path) -> Path:
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    return out_dir / "HI-Small"


def test_reports_volumes_and_prevalence(dataset_dir: Path):
    p = profile_dataset(dataset_dir)
    assert p.transaction_count == 5
    assert p.account_count == 8
    assert p.positive_count == 2
    assert p.positive_rate == pytest.approx(0.4)


def test_counts_distinct_transacting_accounts_not_registry_size(dataset_dir: Path):
    """Only 8 of the registry's accounts actually transact in the fixture."""
    p = profile_dataset(dataset_dir)
    assert p.transacting_account_count == 8


def test_breaks_down_currencies_and_formats(dataset_dir: Path):
    p = profile_dataset(dataset_dir)
    assert p.payment_format_counts == {
        "ACH": 2,
        "Cheque": 1,
        "Reinvestment": 1,
        "Wire": 1,
    }
    # Payment currency, not receiving: row 3 pays Euro but receives Yuan.
    assert p.payment_currency_counts == {"US Dollar": 3, "Euro": 2}


def test_reports_amount_quantiles_per_currency_without_mixing(dataset_dir: Path):
    """Totals are never summed across currencies (plan section 3)."""
    p = profile_dataset(dataset_dir)
    usd = p.amount_by_currency["US Dollar"]
    assert usd["count"] == 3
    assert usd["min"] == pytest.approx(0.01)
    assert usd["max"] == pytest.approx(6990.87)
    assert "Euro" in p.amount_by_currency


def test_reports_observation_window_in_days(dataset_dir: Path):
    p = profile_dataset(dataset_dir)
    assert p.timestamp_min == "2022-09-01T00:06:00"
    assert p.timestamp_max == "2022-09-02T09:14:00"
    assert p.span_days == pytest.approx(1.3805555, abs=1e-5)


def test_counts_self_transfers_and_cross_currency(dataset_dir: Path):
    p = profile_dataset(dataset_dir)
    assert p.self_transfer_count == 1
    assert p.cross_currency_count == 1
