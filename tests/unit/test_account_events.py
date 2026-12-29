"""The long account-event view: two rows per transaction, one per side."""

from datetime import datetime

import polars as pl

from aml.features.events import build_account_events


def _tx() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "transaction_id": ["T0", "T1"],
            "row_id": pl.Series([0, 1], dtype=pl.UInt32),
            "timestamp": [datetime(2022, 9, 1, 0), datetime(2022, 9, 1, 1)],
            "from_account_id": ["A", "B"],
            "to_account_id": ["B", "A"],
            "amount_paid": [100.0, 50.0],
            "payment_currency": ["US Dollar", "Euro"],
            "amount_received": [100.0, 45.0],
            "receiving_currency": ["US Dollar", "US Dollar"],
            "payment_format": ["ACH", "Wire"],
        }
    )


def test_each_transaction_yields_one_event_per_side():
    events = build_account_events(_tx().lazy()).collect()
    assert events.height == 4
    assert set(events["direction"]) == {"out", "in"}


def test_outgoing_event_uses_the_paid_amount_and_currency():
    events = build_account_events(_tx().lazy()).collect()
    out = events.filter((pl.col("transaction_id") == "T1") & (pl.col("direction") == "out"))
    assert out["account_id"][0] == "B"
    assert out["counterparty_id"][0] == "A"
    assert out["amount"][0] == 50.0
    assert out["currency"][0] == "Euro"


def test_incoming_event_uses_the_received_amount_and_currency():
    """A cross-currency transfer debits one currency and credits another."""
    events = build_account_events(_tx().lazy()).collect()
    inc = events.filter((pl.col("transaction_id") == "T1") & (pl.col("direction") == "in"))
    assert inc["account_id"][0] == "A"
    assert inc["amount"][0] == 45.0
    assert inc["currency"][0] == "US Dollar"


def test_events_are_ordered_by_account_then_time():
    events = build_account_events(_tx().lazy()).collect()
    per_account = events.group_by("account_id").agg(pl.col("timestamp"))
    for stamps in per_account["timestamp"]:
        assert list(stamps) == sorted(stamps)
