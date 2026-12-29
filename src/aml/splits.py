"""Reproducible chronological train/validation/test partitioning.

The AMLworld paper splits each dataset chronologically 60/20/20, so the splits
here are defined by *timestamp boundaries* rather than row counts. Boundaries
are inclusive upper bounds, which guarantees that rows sharing a timestamp
never straddle a split — otherwise an identical-timestamp pair could put a
transaction's own context on the other side of the cut.

Because ties are respected, the realised row fractions drift slightly from
60/20/20. The achieved counts are recorded rather than forced.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import polars as pl

SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class SplitBoundaries:
    """Inclusive upper timestamp bounds for the train and validation splits."""

    train_end: datetime
    validation_end: datetime
    train_fraction: float
    validation_fraction: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "train_end": self.train_end.isoformat(),
            "validation_end": self.validation_end.isoformat(),
            "train_fraction": self.train_fraction,
            "validation_fraction": self.validation_fraction,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SplitBoundaries:
        return cls(
            train_end=datetime.fromisoformat(data["train_end"]),
            validation_end=datetime.fromisoformat(data["validation_end"]),
            train_fraction=float(data["train_fraction"]),
            validation_fraction=float(data["validation_fraction"]),
        )


def compute_split_boundaries(
    frame: pl.DataFrame | pl.LazyFrame,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    timestamp_column: str = "timestamp",
) -> SplitBoundaries:
    """Find the timestamp cuts that place ``train_fraction`` of rows first.

    ``frame`` must already be in chronological order — the ingestion step sorts
    it — because the cut is taken by row position.
    """
    test_fraction = 1.0 - train_fraction - validation_fraction
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or test_fraction <= 0:
        raise ValueError(
            "train_fraction and validation_fraction must be in (0, 1) and sum to 1 "
            f"with a positive remainder; got {train_fraction} and {validation_fraction}"
        )

    lazy = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    stamps = lazy.select(timestamp_column).collect()[timestamp_column]
    n = stamps.len()
    if n == 0:
        raise ValueError("cannot split an empty frame")
    if not stamps.is_sorted():
        raise ValueError(
            f"{timestamp_column!r} must be in chronological order before splitting"
        )

    train_index = max(int(n * train_fraction) - 1, 0)
    validation_index = max(int(n * (train_fraction + validation_fraction)) - 1, train_index)
    boundaries = SplitBoundaries(
        train_end=stamps[train_index],
        validation_end=stamps[validation_index],
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )

    # Respecting ties can collapse a split entirely: if one timestamp covers
    # more than the train fraction, validation and test both land past the end
    # of the data. Silently returning a 100/0/0 split would mean "evaluating"
    # a model on nothing, so this is an error rather than a warning.
    empty = [
        name
        for name, count in _split_sizes(stamps, boundaries).items()
        if count == 0
    ]
    if empty:
        raise ValueError(
            f"chronological split leaves {', '.join(empty)} empty: "
            f"{n} rows span only {stamps.n_unique()} distinct timestamps, and the "
            f"{train_fraction:.0%} boundary falls at {boundaries.train_end}. "
            "Use a longer window or coarser fractions."
        )
    return boundaries


def _split_sizes(stamps: pl.Series, boundaries: SplitBoundaries) -> dict[str, int]:
    """Row count per split, used to reject a split that collapses."""
    train = int((stamps <= boundaries.train_end).sum())
    through_validation = int((stamps <= boundaries.validation_end).sum())
    return {
        "train": train,
        "validation": through_validation - train,
        "test": stamps.len() - through_validation,
    }


def assign_splits(
    frame: pl.DataFrame | pl.LazyFrame,
    boundaries: SplitBoundaries,
    timestamp_column: str = "timestamp",
) -> pl.DataFrame:
    """Add a ``split`` column of ``train`` / ``validation`` / ``test``."""
    lazy = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    ts = pl.col(timestamp_column)
    return lazy.with_columns(
        split=pl.when(ts <= pl.lit(boundaries.train_end))
        .then(pl.lit("train"))
        .when(ts <= pl.lit(boundaries.validation_end))
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
    ).collect()
