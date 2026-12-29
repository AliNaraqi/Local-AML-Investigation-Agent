"""Chronological 60/20/20 partitioning."""

from datetime import datetime

import polars as pl
import pytest

from aml.splits import SplitBoundaries, assign_splits, compute_split_boundaries


def _frame(n: int = 10) -> pl.DataFrame:
    """n transactions, one per hour, already in chronological order."""
    return pl.DataFrame(
        {
            "transaction_id": [f"T{i}" for i in range(n)],
            "row_id": pl.Series(range(n), dtype=pl.UInt32),
            "timestamp": [datetime(2022, 9, 1, i) for i in range(n)],
        }
    )


def test_boundaries_follow_the_published_60_20_20_fractions():
    b = compute_split_boundaries(_frame(10))
    assert b.train_end == datetime(2022, 9, 1, 5)
    assert b.validation_end == datetime(2022, 9, 1, 7)


def test_splits_are_contiguous_in_time_and_cover_every_row():
    out = assign_splits(_frame(10), compute_split_boundaries(_frame(10)))
    counts = dict(out.group_by("split").len().iter_rows())
    assert counts == {"train": 6, "validation": 2, "test": 2}
    assert out["split"].null_count() == 0


def test_no_train_row_is_later_than_any_test_row():
    out = assign_splits(_frame(10), compute_split_boundaries(_frame(10)))
    train_max = out.filter(pl.col("split") == "train")["timestamp"].max()
    test_min = out.filter(pl.col("split") == "test")["timestamp"].min()
    assert train_max < test_min


def test_tied_timestamps_never_straddle_a_boundary():
    """Every row sharing a boundary timestamp must land in the same split."""
    tied = pl.DataFrame(
        {
            "transaction_id": [f"T{i}" for i in range(10)],
            "row_id": pl.Series(range(10), dtype=pl.UInt32),
            # 6 rows share 09-01, forcing the 60% cut inside the tie, with
            # enough later days that no split collapses.
            "timestamp": [datetime(2022, 9, 1)] * 6
            + [datetime(2022, 9, 2)] * 2
            + [datetime(2022, 9, 3)] * 2,
        }
    )
    out = assign_splits(tied, compute_split_boundaries(tied))
    per_ts = out.group_by("timestamp").agg(pl.col("split").n_unique().alias("n"))
    assert per_ts["n"].max() == 1


def test_boundaries_round_trip_through_json():
    b = compute_split_boundaries(_frame(10))
    assert SplitBoundaries.from_dict(b.to_dict()) == b


def test_rejects_unsorted_input():
    unsorted = _frame(10).reverse()
    with pytest.raises(ValueError, match="chronological"):
        compute_split_boundaries(unsorted)


def test_rejects_fractions_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        compute_split_boundaries(_frame(10), train_fraction=0.6, validation_fraction=0.5)


def test_rejects_a_frame_whose_timestamps_cannot_fill_three_splits():
    """Review finding 4: two distinct timestamps silently produced an empty
    validation and test split, so a model would have been 'evaluated' on nothing.
    """
    coarse = pl.DataFrame(
        {
            "transaction_id": [f"T{i}" for i in range(10)],
            "row_id": pl.Series(range(10), dtype=pl.UInt32),
            "timestamp": [datetime(2022, 9, 1)] * 9 + [datetime(2022, 9, 2)],
        }
    )
    with pytest.raises(ValueError, match="empty"):
        compute_split_boundaries(coarse)


def test_reports_which_split_would_be_empty():
    single = pl.DataFrame(
        {
            "transaction_id": ["T0", "T1"],
            "row_id": pl.Series([0, 1], dtype=pl.UInt32),
            "timestamp": [datetime(2022, 9, 1)] * 2,
        }
    )
    with pytest.raises(ValueError, match="validation"):
        compute_split_boundaries(single)
