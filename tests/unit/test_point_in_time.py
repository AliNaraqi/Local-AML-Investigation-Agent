"""Strict point-in-time semantics.

A feature "as of" transaction T may only see transactions with a timestamp
*strictly earlier* than T's. Rows sharing T's timestamp are invisible, because
their ordering within the minute is an artifact of file order, not of time.
"""

from datetime import datetime

import polars as pl
import pytest

from aml.features.events import build_account_events
from aml.features.point_in_time import add_point_in_time_features


def _events(rows: list[tuple]) -> pl.LazyFrame:
    """rows: (transaction_id, row_id, minute, from, to, amount, currency, format)."""
    return build_account_events(
        pl.DataFrame(
            {
                "transaction_id": [r[0] for r in rows],
                "row_id": pl.Series([r[1] for r in rows], dtype=pl.UInt32),
                "timestamp": [datetime(2022, 9, 1, 0, r[2]) for r in rows],
                "from_account_id": [r[3] for r in rows],
                "to_account_id": [r[4] for r in rows],
                "amount_paid": [float(r[5]) for r in rows],
                "payment_currency": [r[6] for r in rows],
                "amount_received": [float(r[5]) for r in rows],
                "receiving_currency": [r[6] for r in rows],
                "payment_format": [r[7] for r in rows],
            }
        ).lazy()
    )


def _side(frame: pl.DataFrame, tx: str, direction: str) -> dict:
    row = frame.filter(
        (pl.col("transaction_id") == tx) & (pl.col("direction") == direction)
    )
    assert row.height == 1, f"{tx}/{direction} matched {row.height} rows"
    return row.to_dicts()[0]


@pytest.fixture
def sequential() -> pl.DataFrame:
    """A sends three payments at minutes 0, 1 and 2."""
    return add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 100, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "C", 300, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "B", 200, "US Dollar", "Wire"),
            ]
        )
    ).collect()


def test_the_first_event_for_an_account_has_no_history(sequential):
    first = _side(sequential, "T0", "out")
    assert first["prior_event_count"] == 0
    assert first["prior_sent_count"] == 0
    assert first["prior_distinct_counterparties"] == 0
    assert first["seconds_since_prior_event"] is None
    assert first["prior_amount_mean_same_currency"] is None


def test_prior_counts_accumulate_over_earlier_events(sequential):
    assert _side(sequential, "T1", "out")["prior_event_count"] == 1
    assert _side(sequential, "T2", "out")["prior_event_count"] == 2
    assert _side(sequential, "T2", "out")["prior_sent_count"] == 2


def test_prior_amount_stats_exclude_the_current_amount(sequential):
    """At T2 the mean must be mean(100, 300) = 200, not mean(100, 300, 200)."""
    third = _side(sequential, "T2", "out")
    assert third["prior_amount_count_same_currency"] == 2
    assert third["prior_amount_sum_same_currency"] == pytest.approx(400.0)
    assert third["prior_amount_mean_same_currency"] == pytest.approx(200.0)
    assert third["prior_amount_max_same_currency"] == pytest.approx(300.0)


def test_seconds_since_prior_event_measures_the_real_gap(sequential):
    assert _side(sequential, "T1", "out")["seconds_since_prior_event"] == 60
    assert _side(sequential, "T2", "out")["seconds_since_prior_event"] == 60


def test_distinct_counterparties_counts_uniques_not_events(sequential):
    """A pays B, then C, then B again: 0, 1, 2 distinct before each."""
    assert _side(sequential, "T0", "out")["prior_distinct_counterparties"] == 0
    assert _side(sequential, "T1", "out")["prior_distinct_counterparties"] == 1
    assert _side(sequential, "T2", "out")["prior_distinct_counterparties"] == 2


def test_repeat_pair_count_tracks_the_specific_counterparty(sequential):
    assert _side(sequential, "T2", "out")["prior_pair_count"] == 1
    assert _side(sequential, "T1", "out")["prior_pair_count"] == 0


def test_rows_sharing_a_timestamp_cannot_see_each_other():
    """The leakage test: three events in the same minute all see zero history."""
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 5, "A", "B", 100, "US Dollar", "ACH"),
                ("T1", 1, 5, "A", "C", 200, "US Dollar", "ACH"),
                ("T2", 2, 5, "A", "D", 300, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    for tx in ("T0", "T1", "T2"):
        side = _side(frame, tx, "out")
        assert side["prior_event_count"] == 0, tx
        assert side["prior_amount_count_same_currency"] == 0, tx
        assert side["prior_distinct_counterparties"] == 0, tx


def test_a_later_minute_sees_the_whole_earlier_minute():
    """The complement: the tie is invisible to its peers but not to the future."""
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 5, "A", "B", 100, "US Dollar", "ACH"),
                ("T1", 1, 5, "A", "C", 200, "US Dollar", "ACH"),
                ("T2", 2, 6, "A", "D", 300, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    later = _side(frame, "T2", "out")
    assert later["prior_event_count"] == 2
    assert later["prior_amount_sum_same_currency"] == pytest.approx(300.0)
    assert later["prior_distinct_counterparties"] == 2


def test_amount_statistics_never_pool_across_currencies():
    """A's USD history must not inform the mean for its first Euro payment."""
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 100, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "B", 900, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "C", 7, "Euro", "ACH"),
            ]
        )
    ).collect()
    euro = _side(frame, "T2", "out")
    assert euro["prior_amount_count_same_currency"] == 0
    assert euro["prior_amount_mean_same_currency"] is None
    # The currency-agnostic event count still sees all three.
    assert euro["prior_event_count"] == 2


def test_incoming_and_outgoing_history_are_tracked_separately():
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "B", "A", 100, "US Dollar", "ACH"),
                ("T1", 1, 1, "C", "A", 100, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "D", 100, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    sending = _side(frame, "T2", "out")
    assert sending["prior_received_count"] == 2
    assert sending["prior_sent_count"] == 0
    assert sending["prior_event_count"] == 2


def test_amount_deviation_is_null_until_there_is_a_spread():
    """A z-score needs at least two prior observations to have a deviation."""
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 100, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "B", 100, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "B", 100, "US Dollar", "ACH"),
                ("T3", 3, 3, "A", "B", 1_000_000, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    assert _side(frame, "T0", "out")["amount_log_zscore_same_currency"] is None
    assert _side(frame, "T1", "out")["amount_log_zscore_same_currency"] is None
    # Three identical priors give zero variance, so a z-score is undefined.
    assert _side(frame, "T3", "out")["amount_log_zscore_same_currency"] is None


def test_amount_deviation_flags_a_spike_against_a_varied_history():
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 100, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "B", 200, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "B", 150, "US Dollar", "ACH"),
                ("T3", 3, 3, "A", "B", 5_000_000, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    spike = _side(frame, "T3", "out")["amount_log_zscore_same_currency"]
    assert spike is not None and spike > 10


def test_every_feature_is_non_negative_or_null(sequential):
    numeric = [
        c
        for c, dtype in sequential.schema.items()
        if dtype.is_numeric() and c.startswith("prior_")
    ]
    assert numeric, "expected prior_* feature columns"
    for col in numeric:
        values = [v for v in sequential[col].to_list() if v is not None]
        assert all(v >= 0 for v in values), col


# --- regressions from the Phase 1 whole-branch review -----------------------


def test_tiny_priors_give_a_plausible_z_score_not_a_million():
    """Review finding 1: Bitcoin amounts of 0.000001 and 0.000006 scored
    |z| = 196,051 under ``log1p`` with a 1e-12 variance floor.

    Those priors differ six-fold, which is real variation, so the right answer
    is not "no score" — it is a sane one. Plain ``log`` makes the statistic
    scale-free and the same inputs land in single digits.
    """
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 0.000001, "Bitcoin", "ACH"),
                ("T1", 1, 1, "A", "B", 0.000006, "Bitcoin", "ACH"),
                ("T2", 2, 2, "A", "B", 1.0, "Bitcoin", "ACH"),
            ]
        )
    ).collect()
    z = _side(frame, "T2", "out")["amount_log_zscore_same_currency"]
    assert z is not None
    assert 1 < z < 50, f"expected a plausible z-score, got {z}"


def test_a_genuinely_varied_small_amount_history_still_scores():
    """The floor must not silence real variation, only numerical noise."""
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 0.01, "Bitcoin", "ACH"),
                ("T1", 1, 1, "A", "B", 0.05, "Bitcoin", "ACH"),
                ("T2", 2, 2, "A", "B", 10.0, "Bitcoin", "ACH"),
            ]
        )
    ).collect()
    z = _side(frame, "T2", "out")["amount_log_zscore_same_currency"]
    assert z is not None and z > 1


def test_a_negative_amount_does_not_poison_later_z_scores():
    """Review finding 3: log1p of a negative amount is NaN, NaN > floor is True,
    and a NaN inside cum_sum poisons every later row for that account+currency.
    """
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", -5.0, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "B", 100.0, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "B", 200.0, "US Dollar", "ACH"),
                ("T3", 3, 3, "A", "B", 150.0, "US Dollar", "ACH"),
                ("T4", 4, 4, "A", "B", 5_000_000.0, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    spike = _side(frame, "T4", "out")["amount_log_zscore_same_currency"]
    assert spike is not None, "a negative amount poisoned the whole account history"
    assert spike == spike, "z-score is NaN"
    assert spike > 5


def test_no_feature_is_ever_nan():
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", -1.0, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "B", 0.0, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "B", 100.0, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    for col, dtype in frame.schema.items():
        if dtype == pl.Float64:
            values = [v for v in frame[col].to_list() if v is not None]
            assert all(v == v for v in values), f"{col} contains NaN"


def test_a_near_constant_history_yields_no_z_score_but_keeps_the_ratio():
    """A 0.1% spread in priors is not a usable scale estimate.

    Priors of 2119.53 and 2116.39 followed by 378,470,000 (a real HI-Small
    account) produced |z| = 11,540: arithmetically right, but the sigma is
    noise. The magnitude belongs in an interpretable ratio instead, which is
    what a report can defensibly quote.
    """
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 2119.53, "Rupee", "ACH"),
                ("T1", 1, 1, "A", "B", 2116.39, "Rupee", "ACH"),
                ("T2", 2, 2, "A", "B", 378_470_000.0, "Rupee", "ACH"),
            ]
        )
    ).collect()
    spike = _side(frame, "T2", "out")
    assert spike["amount_log_zscore_same_currency"] is None
    ratio = spike["amount_log_ratio_to_prior_mean"]
    assert ratio is not None and ratio > 11  # log(378.47e6 / 2118) ~ 11.99


def test_the_ratio_is_zero_for_an_amount_equal_to_its_prior_mean():
    frame = add_point_in_time_features(
        _events(
            [
                ("T0", 0, 0, "A", "B", 100.0, "US Dollar", "ACH"),
                ("T1", 1, 1, "A", "B", 300.0, "US Dollar", "ACH"),
                ("T2", 2, 2, "A", "B", 200.0, "US Dollar", "ACH"),
            ]
        )
    ).collect()
    assert _side(frame, "T2", "out")["amount_log_ratio_to_prior_mean"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_the_ratio_is_null_with_no_prior_history():
    frame = add_point_in_time_features(
        _events([("T0", 0, 0, "A", "B", 100.0, "US Dollar", "ACH")])
    ).collect()
    assert _side(frame, "T0", "out")["amount_log_ratio_to_prior_mean"] is None
