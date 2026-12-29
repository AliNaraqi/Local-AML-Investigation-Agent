"""Leakage audits against the real ingested HI-Small release.

Marked ``slow``: these need ``aml ingest`` and ``aml features`` to have run.
Run with ``pytest -m slow``.
"""


import polars as pl
import pytest

from aml import paths

DATASET_DIR = paths.processed_dir() / "HI-Small"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (DATASET_DIR / "features.parquet").exists(),
        reason="run `aml ingest` and `aml features` for HI-Small first",
    ),
]


@pytest.fixture(scope="module")
def features() -> pl.LazyFrame:
    return pl.scan_parquet(DATASET_DIR / "features.parquet")


def test_no_label_or_typology_column_reaches_the_feature_table(features):
    offenders = [
        c
        for c in features.collect_schema().names()
        if any(m in c.lower() for m in ("launder", "label", "pattern", "is_sar"))
    ]
    assert offenders == []


@pytest.mark.parametrize("side", ["from", "to"])
def test_transactions_sharing_a_minute_have_identical_history(features, side):
    """The core as-of guarantee, at real scale, on both sides.

    HI-Small has ~238k (sending account, minute) groups holding several
    transactions, the largest 103. If any point-in-time feature varies inside
    such a group, one transaction saw another from the same minute. The
    receiving side is audited too: it is computed by the same code path, so an
    audit of only one side would let a regression in the other ship.
    """
    groups = (
        features.group_by(f"{side}_account_id", "timestamp")
        .agg(
            pl.len().alias("rows"),
            pl.col(f"{side}_prior_event_count").n_unique().alias("u_count"),
            pl.col(f"{side}_prior_distinct_counterparties").n_unique().alias("u_cp"),
            pl.col(f"{side}_seconds_since_prior_event").n_unique().alias("u_gap"),
            pl.col(f"{side}_prior_sent_count").n_unique().alias("u_sent"),
            pl.col(f"{side}_prior_received_count").n_unique().alias("u_recv"),
        )
        .filter(pl.col("rows") > 1)
        .collect()
    )
    assert groups.height > 100_000, "expected many same-minute groups to audit"

    violations = groups.filter(
        pl.max_horizontal("u_count", "u_cp", "u_gap", "u_sent", "u_recv") > 1
    )
    assert violations.height == 0, violations.head().to_dicts()


@pytest.mark.parametrize("side", ["from", "to"])
def test_currency_partitioned_history_is_also_minute_invariant(features, side):
    """The currency partition is a separate code path from the account one.

    An account whose events in a single minute span two currencies is where a
    mis-specified partition would show up, so the audit groups by currency too.
    """
    # Each side is partitioned by the currency *it* sees: the sender's
    # payment currency, the receiver's receiving currency.
    currency = "payment_currency" if side == "from" else "receiving_currency"
    groups = (
        features.group_by(f"{side}_account_id", currency, "timestamp")
        .agg(
            pl.len().alias("rows"),
            pl.col(f"{side}_prior_amount_count_same_currency").n_unique().alias("u_n"),
            pl.col(f"{side}_prior_amount_sum_same_currency").n_unique().alias("u_sum"),
            pl.col(f"{side}_prior_amount_max_same_currency").n_unique().alias("u_max"),
        )
        .filter(pl.col("rows") > 1)
        .collect()
    )
    assert groups.height > 10_000, "expected many same-minute currency groups"
    violations = groups.filter(pl.max_horizontal("u_n", "u_sum", "u_max") > 1)
    assert violations.height == 0, violations.head().to_dicts()


def test_directed_pair_history_is_also_minute_invariant(features):
    """The repeat-counterparty partition, likewise its own code path."""
    groups = (
        features.group_by("from_account_id", "to_account_id", "timestamp")
        .agg(
            pl.len().alias("rows"),
            pl.col("from_prior_pair_count").n_unique().alias("u_pair"),
        )
        .filter(pl.col("rows") > 1)
        .collect()
    )
    assert groups.height > 10_000, "expected many same-minute pair groups"
    assert groups.filter(pl.col("u_pair") > 1).height == 0


def test_no_feature_is_nan_or_infinite_at_scale(features):
    """Review findings 1 and 3: NaN clears a `> floor` gate and a single NaN
    poisons a whole account's running sums, so the shipped artifact is checked.
    """
    numeric = [
        c
        for c, dtype in features.collect_schema().items()
        if dtype in (pl.Float64, pl.Float32)
    ]
    bad = features.select(
        [
            (pl.col(c).is_not_null() & ~pl.col(c).is_finite()).sum().alias(c)
            for c in numeric
        ]
    ).collect()
    offenders = {c: int(bad[c].item()) for c in numeric if int(bad[c].item()) > 0}
    assert offenders == {}


def test_z_scores_stay_in_a_physically_plausible_range(features):
    """A z-score past a few hundred means the gate let numerical noise through
    rather than measuring behaviour — the 1e-12 variance floor did exactly that.
    """
    extremes = features.select(
        [
            pl.col(c).abs().max().alias(c)
            for c in (
                "from_amount_log_zscore_same_currency",
                "to_amount_log_zscore_same_currency",
            )
        ]
    ).collect()
    for col in extremes.columns:
        peak = extremes[col].item()
        # Bounded by construction: log1p amounts span ~0..23.5 and the log-std
        # floor is 0.05, so ~470 is the ceiling a correct gate can produce.
        assert peak is None or peak < 500, f"{col} reaches {peak}"


def test_prior_event_count_never_decreases_for_an_account(features):
    busiest = (
        features.group_by("from_account_id")
        .agg(pl.len().alias("n"))
        .sort("n", descending=True)
        .head(1)
        .collect()["from_account_id"][0]
    )
    history = (
        features.filter(pl.col("from_account_id") == busiest)
        .select("timestamp", "from_prior_event_count")
        .sort("timestamp")
        .collect()
    )
    assert history.height > 1000
    assert history["from_prior_event_count"].is_sorted()


def test_splits_are_time_ordered_against_the_feature_table(features):
    """No test-split transaction may predate a train-split one."""
    joined = features.select("transaction_id", "timestamp").join(
        pl.scan_parquet(DATASET_DIR / "splits.parquet"), on="transaction_id"
    )
    bounds = (
        joined.group_by("split")
        .agg(pl.col("timestamp").min().alias("lo"), pl.col("timestamp").max().alias("hi"))
        .collect()
        .to_dicts()
    )
    by_split = {b["split"]: b for b in bounds}
    assert by_split["train"]["hi"] < by_split["validation"]["lo"]
    assert by_split["validation"]["hi"] < by_split["test"]["lo"]
