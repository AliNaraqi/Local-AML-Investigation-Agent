"""Canonical identifier construction."""

import polars as pl
import pytest

from aml.ids import account_id_expr, normalize_bank_id_expr, transaction_id_expr


def test_normalize_bank_id_strips_leading_zeros():
    """Trans files zero-pad bank ids; the accounts file does not."""
    df = pl.DataFrame({"bank": ["010", "03208", "0240229", "331579", "001"]})
    out = df.select(normalize_bank_id_expr("bank").alias("bank_id"))
    assert out["bank_id"].to_list() == [10, 3208, 240229, 331579, 1]
    assert out["bank_id"].dtype == pl.UInt32


def test_account_id_joins_bank_and_account_number():
    df = pl.DataFrame({"bank_id": [10, 3208], "acct": ["8000EBD30", "8000F4580"]})
    out = df.select(account_id_expr("bank_id", "acct").alias("account_id"))
    assert out["account_id"].to_list() == ["10:8000EBD30", "3208:8000F4580"]


def test_account_id_distinguishes_same_number_at_different_banks():
    """518,573 distinct numbers over 518,581 accounts: the number alone collides."""
    df = pl.DataFrame({"bank_id": [10, 99], "acct": ["8000EBD30", "8000EBD30"]})
    ids = df.select(account_id_expr("bank_id", "acct").alias("a"))["a"].to_list()
    assert ids[0] != ids[1]


def test_transaction_id_is_zero_padded_and_dataset_scoped():
    df = pl.DataFrame({"row_id": pl.Series([0, 1, 5078344], dtype=pl.UInt32)})
    out = df.select(transaction_id_expr("HI-Small", "row_id").alias("tx"))
    assert out["tx"].to_list() == [
        "HI-Small-00000000",
        "HI-Small-00000001",
        "HI-Small-05078344",
    ]


def test_transaction_id_rejects_unknown_dataset():
    with pytest.raises(ValueError, match="dataset"):
        transaction_id_expr("Not-A-Dataset", "row_id")
