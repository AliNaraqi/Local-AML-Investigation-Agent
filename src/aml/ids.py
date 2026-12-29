"""Canonical, deterministic identifiers.

Account numbers are only unique *within* a bank in the AMLworld release
(518,573 distinct numbers across 518,581 accounts in HI-Small), so every
account is keyed by ``{bank_id}:{account_number}``.

Transactions ship with no identifier at all, so the 0-based row index of the
source CSV is the key. It is stable for a fixed release — recorded alongside the
file checksum in the ingestion manifest — and survives the chronological
re-sort, which reorders rows but never renumbers them.
"""

from __future__ import annotations

import polars as pl

from aml.datasets import ROW_ID_WIDTH, get_dataset


def normalize_bank_id_expr(column: str) -> pl.Expr:
    """Parse a possibly zero-padded bank id into a ``UInt32``.

    The transaction files zero-pad bank ids to varying widths (``010``,
    ``03208``, ``0240229``) while the accounts file does not (``210``,
    ``331579``). Without this, every transaction-to-account join misses.
    """
    return pl.col(column).cast(pl.String).str.strip_chars_start("0").pipe(
        lambda e: pl.when(e.str.len_chars() == 0).then(pl.lit("0")).otherwise(e)
    ).cast(pl.UInt32)


def account_id_expr(bank_column: str, account_column: str) -> pl.Expr:
    """Build ``{bank_id}:{account_number}`` from a normalized bank id."""
    return pl.format("{}:{}", pl.col(bank_column).cast(pl.String), pl.col(account_column))


def transaction_id_expr(dataset: str, row_id_column: str) -> pl.Expr:
    """Build ``{dataset}-{row_id:08d}``; raises for an unknown dataset name."""
    get_dataset(dataset)  # fail fast on a typo rather than minting bad ids
    return pl.format(
        "{}-{}",
        pl.lit(dataset),
        pl.col(row_id_column).cast(pl.String).str.pad_start(ROW_ID_WIDTH, "0"),
    )
