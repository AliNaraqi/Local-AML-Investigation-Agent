"""Canonical schema for the IBM AMLworld transaction and account files.

The raw transaction header repeats the name ``Account`` for both the sender and
the receiver, so columns are mapped **by position**, never by name.
"""

from __future__ import annotations

import polars as pl

#: Raw transaction header, in file order. Position 2 and 4 are both ``Account``.
RAW_TRANSACTION_HEADER: tuple[str, ...] = (
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
)

#: Canonical transaction column names, in raw file order.
TRANSACTION_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
)

#: Raw account header, in file order.
RAW_ACCOUNT_HEADER: tuple[str, ...] = (
    "Bank Name",
    "Bank ID",
    "Account Number",
    "Entity ID",
    "Entity Name",
)

#: Canonical account column names, in raw file order.
ACCOUNT_COLUMNS: tuple[str, ...] = (
    "bank_name",
    "bank_id",
    "account_number",
    "entity_id",
    "entity_name",
)

#: Columns of the agent-visible transaction table. ``is_laundering`` is absent by
#: design: labels live only in the label table (plan section 9, label isolation).
TRANSACTION_SCHEMA: dict[str, pl.DataType] = {
    "transaction_id": pl.String,
    "row_id": pl.UInt32,
    "timestamp": pl.Datetime("us"),
    "from_bank": pl.UInt32,
    "from_account": pl.String,
    "from_account_id": pl.String,
    "to_bank": pl.UInt32,
    "to_account": pl.String,
    "to_account_id": pl.String,
    "amount_received": pl.Float64,
    "receiving_currency": pl.String,
    "amount_paid": pl.Float64,
    "payment_currency": pl.String,
    "payment_format": pl.String,
    "is_self_transfer": pl.Boolean,
    "is_cross_currency": pl.Boolean,
}

#: Columns of the label table. Never exposed to MCP tools or agent prompts.
LABEL_SCHEMA: dict[str, pl.DataType] = {
    "transaction_id": pl.String,
    "is_laundering": pl.Int8,
}

ACCOUNT_SCHEMA: dict[str, pl.DataType] = {
    "account_id": pl.String,
    "bank_id": pl.UInt32,
    "account_number": pl.String,
    "bank_name": pl.String,
    "entity_id": pl.String,
    "entity_name": pl.String,
}

#: Timestamp format used throughout the AMLworld release.
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"
