"""Turn transaction scores into account-level alerts.

The published AMLworld benchmark classifies *transactions*. An investigation,
though, is opened on an *account* over a period of time, so detection output
has to be aggregated before Phase 4 can act on it.

That aggregation creates a second, different problem with its own labels and
its own metrics, and the two must never be compared to each other: an
account-level F1 is not a transaction-level F1 and does not belong in the same
table as the paper's 63.23%.

Three decisions are explicit here:

- **Both sides count.** An account is a subject of investigation whether it
  sent or received, so each transaction contributes to two accounts.
- **Windows partition time** from the first scored transaction, so one account
  can alert in several windows and each alert names its own period.
- **Counts are of *scored* transactions.** Scores exist only for the split being
  evaluated, so an alert window that straddles a split boundary contains more
  transactions than the alert counted. The evidence layer reports the full
  figure for the same window; a report must not present the two as one number.
- **An account-window is positive** if it took part in at least one labelled
  laundering transaction in that window, as either party.
"""

from __future__ import annotations

import polars as pl

#: Default investigation window. The AMLworld small releases span ~18 days, so
#: 7 days gives an account a usable history while still producing more than one
#: window over the test split.
DEFAULT_WINDOW_DAYS = 7

_SECONDS_PER_DAY = 86_400


def _to_account_events(scored: pl.DataFrame) -> pl.DataFrame:
    """One row per (transaction, account side), carrying the transaction's score."""
    sides = [
        scored.select(
            "transaction_id",
            "timestamp",
            "score",
            account_id=pl.col(column),
        )
        for column in ("from_account_id", "to_account_id")
    ]
    return pl.concat(sides)


def _with_windows(events: pl.DataFrame, window_days: int) -> pl.DataFrame:
    """Assign each event a window index counted from the first observed day.

    Anchored to the data, not to the clock, so a run is reproducible whenever
    it executes — and truncated to midnight, so a window's bounds read as whole
    days. These bounds are quoted verbatim in investigation reports later, where
    "2022-09-01 to 2022-09-08" is a period an analyst can check and
    "2022-09-01 10:00 to 2022-09-08 10:00" is an artifact of which transaction
    happened to be first.
    """
    if window_days <= 0:
        raise ValueError(f"window_days must be positive, got {window_days}")

    origin = events["timestamp"].min().replace(hour=0, minute=0, second=0, microsecond=0)
    window_seconds = window_days * _SECONDS_PER_DAY
    return events.with_columns(
        window_index=(
            (pl.col("timestamp") - pl.lit(origin)).dt.total_seconds() // window_seconds
        ).cast(pl.Int32),
    ).with_columns(
        window_start=pl.lit(origin) + pl.duration(seconds=pl.col("window_index") * window_seconds),
        window_end=pl.lit(origin)
        + pl.duration(seconds=(pl.col("window_index") + 1) * window_seconds),
    )


def aggregate_account_scores(
    scored: pl.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
    top_k: int = 3,
) -> pl.DataFrame:
    """Summarise transaction scores per account and window.

    Returns both ``max_score`` and ``top_k_mean_score``. The maximum is the
    plan's starting point and is the most sensitive; the top-k mean is steadier
    for accounts with many transactions, where a single high score may be noise.
    Which one drives alerting is selected on validation, never on test.
    """
    events = _with_windows(_to_account_events(scored), window_days)
    return (
        events.group_by("account_id", "window_index")
        .agg(
            window_start=pl.col("window_start").first(),
            window_end=pl.col("window_end").first(),
            max_score=pl.col("score").max(),
            mean_score=pl.col("score").mean(),
            top_k_mean_score=pl.col("score").top_k(top_k).mean(),
            # Named for what it counts: transactions the model *scored*. Scores
            # exist only for the split being evaluated, so a window straddling a
            # split boundary holds more transactions than this. The evidence
            # layer reports the full figure, and the two must not be conflated.
            scored_transaction_count=pl.len(),
            transaction_ids=pl.col("transaction_id"),
        )
        .sort("account_id", "window_index")
    )


def derive_account_labels(
    scored: pl.DataFrame,
    labels: pl.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
) -> pl.DataFrame:
    """Label each account-window from the transactions it contains.

    Defined before any evaluation and keyed identically to
    :func:`aggregate_account_scores`, so the two join one-to-one. Sender and
    receiver are both included: a mule receiving laundered funds is a true
    positive for an account-level alert even though it sent nothing.
    """
    events = _with_windows(_to_account_events(scored), window_days)
    return (
        events.join(labels.select("transaction_id", "is_laundering"), on="transaction_id")
        .group_by("account_id", "window_index")
        .agg(
            is_laundering_account=pl.col("is_laundering").max().cast(pl.Int8),
            laundering_transaction_count=pl.col("is_laundering").sum(),
        )
        .sort("account_id", "window_index")
    )


def generate_alerts(
    scored: pl.DataFrame,
    threshold: float,
    window_days: int = DEFAULT_WINDOW_DAYS,
    score_column: str = "max_score",
    top_k: int = 3,
) -> pl.DataFrame:
    """Account-windows whose aggregated score reaches ``threshold``.

    One row per account-window by construction — the grouping deduplicates —
    so an account is never queued twice for the same period.
    """
    aggregated = aggregate_account_scores(scored, window_days=window_days, top_k=top_k)
    if score_column not in aggregated.columns:
        raise ValueError(
            f"unknown score column {score_column!r}; "
            f"expected one of max_score, mean_score, top_k_mean_score"
        )
    return (
        aggregated.filter(pl.col(score_column) >= threshold)
        .with_columns(alert_score=pl.col(score_column), alert_basis=pl.lit(score_column))
        .sort("alert_score", descending=True)
    )
