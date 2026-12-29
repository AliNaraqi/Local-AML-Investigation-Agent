"""Strictly causal account-history features.

**The as-of rule.** A feature attached to a transaction at time *T* may only
read events with a timestamp *strictly earlier* than *T*. AMLworld timestamps
are minute-resolution, so roughly two hundred HI-Small transactions share any
given minute; their order inside that minute is CSV file order, not chronology.
Letting one see another would be leakage dressed up as history.

Every feature is therefore the value of a cumulative aggregate taken at the
*first row of the current timestamp group* — the account's history immediately
before the minute began. Rows sharing a minute all see identical history, and
the whole minute becomes visible to the next one.

Amount statistics are additionally partitioned by currency, since the release
mixes 15 currencies with no conversion table.
"""

from __future__ import annotations

import polars as pl

#: Minimum standard deviation of log-amounts for a z-score to be meaningful.
#:
#: A *variance* floor is the wrong scale entirely: 1e-12 of variance is 1e-6 of
#: standard deviation, which Bitcoin amounts of 0.000001 and 0.000006 clear
#: easily — and then divide by, yielding z-scores past a million.
#:
#: 0.05 is a relative spread of about 5% and was chosen by measurement, not
#: taste: across HI-Small's 189,727 (account, currency) groups with at least
#: three events, the 5th percentile of log-amount standard deviation is 0.369,
#: so this floor sits an order of magnitude below ordinary variation while
#: nulling only a small minority of groups. Those are accounts that repeat a
#: near-identical amount, where a "sigma count" measures rounding rather than
#: behaviour — one real account paid 2119.53, then 2116.39, then 378,470,000
#: and scored |z| = 11,540. The magnitude of such a jump is carried by
#: ``amount_log_ratio_to_prior_mean`` instead, which needs no variance estimate
#: and stays interpretable.
#:
#: It also bounds the statistic: log amounts span roughly -14..23.5 in this
#: release, so no |z| far above a few hundred is reachable.
_MIN_LOG_STD = 0.05

#: Features that count events, and so are 0 rather than null with no history.
_COUNT_FEATURES = (
    "prior_event_count",
    "prior_sent_count",
    "prior_received_count",
    "prior_distinct_counterparties",
    "prior_distinct_payment_formats",
    "prior_pair_count",
    "prior_amount_count_same_currency",
)

#: Features whose null means "no history", which stays null — a missing gap or
#: mean is information, and filling it with 0 would invent a fact.
_NULLABLE_FEATURES = (
    "seconds_since_prior_event",
    "prior_amount_sum_same_currency",
    "prior_amount_mean_same_currency",
    "prior_amount_max_same_currency",
    "amount_log_zscore_same_currency",
    "amount_log_ratio_to_prior_mean",
)

FEATURE_COLUMNS = (*_COUNT_FEATURES, *_NULLABLE_FEATURES)

#: Partition keys. ``timestamp`` is appended to each when reaching back to the
#: start of the current minute.
_ACCOUNT = ["account_id"]
_ACCOUNT_CURRENCY = ["account_id", "currency"]
_DIRECTED_PAIR = ["account_id", "counterparty_id", "direction"]


def _safe_log_amount() -> pl.Expr:
    """``log(amount)``, or null where that is not a real number.

    Plain ``log``, not ``log1p``, because these statistics measure *relative*
    deviation and only ``log`` is scale-free: a five-fold jump is the same
    distance whether the amounts are 0.01 and 0.05 or 1000 and 5000. Under
    ``log1p``, ``log1p(x) ~ x`` for x well below 1, so Bitcoin amounts around
    0.01 collapse to near-zero spread and any floor on them acts as an absolute
    threshold on raw amounts rather than a relative one. (``log1p`` remains the
    right transform for the model's own amount feature, where zero must map to
    zero and absolute scale is what matters.)

    The release's amounts are strictly positive — HI-Small's minimum is 1e-6,
    with no zeros and no negatives — so the gate costs nothing and exists for
    safety: ``log`` of zero is -inf and of a negative is NaN, and a single
    non-finite value inside ``cum_sum`` poisons every later row for that account
    and currency, silently erasing its whole amount history. Polars' ``cum_sum``
    skips nulls, so mapping bad values to null contains the damage to the row
    that caused it.
    """
    return pl.when(pl.col("amount") > 0).then(pl.col("amount").log()).otherwise(None)


def _inclusive_priors() -> dict[str, pl.Expr]:
    """Cumulative aggregates shifted back one row, per partition.

    Still includes rows sharing the current timestamp; :func:`_to_strict`
    removes them. Kept as a separate pass because two chained ``.over()`` calls
    in one expression do not compose in Polars — the second discards the first.
    """
    log_amount = _safe_log_amount()
    running_index = pl.int_range(1, pl.len() + 1)
    return {
        "_inc_event_count": running_index.shift(1).over(_ACCOUNT),
        "_inc_sent_count": (pl.col("direction") == "out")
        .cast(pl.Int64)
        .cum_sum()
        .shift(1)
        .over(_ACCOUNT),
        "_inc_received_count": (pl.col("direction") == "in")
        .cast(pl.Int64)
        .cum_sum()
        .shift(1)
        .over(_ACCOUNT),
        "_inc_timestamp": pl.col("timestamp").shift(1).over(_ACCOUNT),
        "_inc_distinct_counterparties": pl.col("counterparty_id")
        .is_first_distinct()
        .cast(pl.Int64)
        .cum_sum()
        .shift(1)
        .over(_ACCOUNT),
        "_inc_distinct_formats": pl.col("payment_format")
        .is_first_distinct()
        .cast(pl.Int64)
        .cum_sum()
        .shift(1)
        .over(_ACCOUNT),
        "_inc_pair_count": running_index.shift(1).over(_DIRECTED_PAIR),
        # Counts only amounts that contributed to the sums below. A running
        # index would count a skipped (negative or non-finite) amount too, and
        # then every mean would divide by one observation too many.
        "_inc_amount_count": log_amount.is_not_null()
        .cast(pl.Int64)
        .cum_sum()
        .shift(1)
        .over(_ACCOUNT_CURRENCY),
        "_inc_amount_sum": pl.when(pl.col("amount") >= 0)
        .then(pl.col("amount"))
        .otherwise(None)
        .cum_sum()
        .shift(1)
        .over(_ACCOUNT_CURRENCY),
        "_inc_amount_max": pl.when(pl.col("amount") >= 0)
        .then(pl.col("amount"))
        .otherwise(None)
        .cum_max()
        .shift(1)
        .over(_ACCOUNT_CURRENCY),
        "_inc_log_sum": log_amount.cum_sum().shift(1).over(_ACCOUNT_CURRENCY),
        "_inc_log_sumsq": (log_amount**2).cum_sum().shift(1).over(_ACCOUNT_CURRENCY),
    }


def _to_strict() -> dict[str, pl.Expr]:
    """Reach back to the start of the current timestamp group.

    The partition here must match the one the cumulative was computed over,
    plus ``timestamp``; otherwise a currency-partitioned sum would be reset by
    another currency's activity in the same minute.
    """

    def at_minute_start(column: str, partition: list[str]) -> pl.Expr:
        return pl.col(column).first().over([*partition, "timestamp"])

    return {
        "prior_event_count": at_minute_start("_inc_event_count", _ACCOUNT),
        "prior_sent_count": at_minute_start("_inc_sent_count", _ACCOUNT),
        "prior_received_count": at_minute_start("_inc_received_count", _ACCOUNT),
        "_prior_timestamp": at_minute_start("_inc_timestamp", _ACCOUNT),
        "prior_distinct_counterparties": at_minute_start(
            "_inc_distinct_counterparties", _ACCOUNT
        ),
        "prior_distinct_payment_formats": at_minute_start("_inc_distinct_formats", _ACCOUNT),
        "prior_pair_count": at_minute_start("_inc_pair_count", _DIRECTED_PAIR),
        "prior_amount_count_same_currency": at_minute_start(
            "_inc_amount_count", _ACCOUNT_CURRENCY
        ),
        "prior_amount_sum_same_currency": at_minute_start(
            "_inc_amount_sum", _ACCOUNT_CURRENCY
        ),
        "prior_amount_max_same_currency": at_minute_start(
            "_inc_amount_max", _ACCOUNT_CURRENCY
        ),
        "_prior_log_sum": at_minute_start("_inc_log_sum", _ACCOUNT_CURRENCY),
        "_prior_log_sumsq": at_minute_start("_inc_log_sumsq", _ACCOUNT_CURRENCY),
    }


def _derived() -> dict[str, pl.Expr]:
    """Statistics that combine several priors at once."""
    n = pl.col("prior_amount_count_same_currency")
    log_mean = pl.col("_prior_log_sum") / n
    # Sample variance from running sums, clamped: E[x^2] - E[x]^2 cancels
    # catastrophically when the priors are identical and can go slightly
    # negative, which would make the sqrt NaN and the z-score enormous.
    log_variance = ((pl.col("_prior_log_sumsq") - n * log_mean**2) / (n - 1)).clip(
        lower_bound=0.0
    )
    log_std = log_variance.sqrt()
    current_log = _safe_log_amount()
    # Every guard is explicit: enough priors, a spread above numerical noise,
    # and finite inputs. `is_finite` is load-bearing — NaN compares true against
    # a floor, so a bare `> _MIN_LOG_STD` would let NaN through.
    scorable = (
        (n >= 2)
        & log_std.is_finite()
        & (log_std > _MIN_LOG_STD)
        & current_log.is_not_null()
        & current_log.is_finite()
        & log_mean.is_finite()
    )
    return {
        "seconds_since_prior_event": (
            pl.col("timestamp") - pl.col("_prior_timestamp")
        ).dt.total_seconds(),
        "prior_amount_mean_same_currency": pl.when(
            (n > 0) & pl.col("prior_amount_sum_same_currency").is_finite()
        )
        .then(pl.col("prior_amount_sum_same_currency") / n)
        .otherwise(None),
        "amount_log_zscore_same_currency": pl.when(scorable)
        .then((current_log - log_mean) / log_std)
        .otherwise(None),
        # Scale-free magnitude that needs no variance estimate, so it survives
        # the near-constant histories the z-score gate rejects. Reads directly
        # as "e^ratio times the account's usual amount in this currency".
        "amount_log_ratio_to_prior_mean": pl.when(
            (n > 0)
            & current_log.is_not_null()
            & pl.col("prior_amount_sum_same_currency").is_finite()
        )
        .then(current_log - (pl.col("prior_amount_sum_same_currency") / n).log())
        .otherwise(None),
    }


def add_point_in_time_features(events: pl.LazyFrame) -> pl.LazyFrame:
    """Attach strictly causal history features to an account-event frame.

    ``events`` comes from :func:`aml.features.events.build_account_events`; it
    is re-sorted here so the function is correct on its own.
    """
    scratch = [
        c
        for c in (*_inclusive_priors(), *_to_strict())
        if c.startswith(("_inc_", "_prior_"))
    ]
    return (
        events.sort("account_id", "timestamp", "row_id")
        .with_columns(**_inclusive_priors())
        .with_columns(**_to_strict())
        .with_columns(**_derived())
        .with_columns([pl.col(c).fill_null(0).cast(pl.Int64) for c in _COUNT_FEATURES])
        .drop(scratch)
    )
