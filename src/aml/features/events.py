"""The long account-event view.

Each transaction becomes two events — one debiting the sender, one crediting
the receiver. Features are then a single pass over one account's own history
rather than two near-duplicate passes over sender and receiver columns.

A cross-currency transfer genuinely debits one currency and credits another, so
the outgoing event carries ``amount_paid``/``payment_currency`` and the incoming
event carries ``amount_received``/``receiving_currency``.
"""

from __future__ import annotations

import polars as pl

#: Columns every event carries, in output order.
EVENT_COLUMNS = [
    "transaction_id",
    "row_id",
    "timestamp",
    "account_id",
    "counterparty_id",
    "direction",
    "amount",
    "currency",
    "payment_format",
]


def _side(tx: pl.LazyFrame, direction: str) -> pl.LazyFrame:
    outgoing = direction == "out"
    return tx.select(
        "transaction_id",
        "row_id",
        "timestamp",
        account_id=pl.col("from_account_id" if outgoing else "to_account_id"),
        counterparty_id=pl.col("to_account_id" if outgoing else "from_account_id"),
        direction=pl.lit(direction),
        amount=pl.col("amount_paid" if outgoing else "amount_received"),
        currency=pl.col("payment_currency" if outgoing else "receiving_currency"),
        payment_format=pl.col("payment_format"),
    )


def build_account_events(transactions: pl.LazyFrame) -> pl.LazyFrame:
    """Explode transactions into one event per account side."""
    return pl.concat([_side(transactions, "out"), _side(transactions, "in")]).sort(
        "account_id", "timestamp", "row_id"
    )
