"""Assemble model matrices from the Phase 1 artifacts.

This module is the **only** place the label table is joined to features. Phase 1
keeps labels in a sibling directory precisely so that this join is a single,
auditable line of code rather than an ambient possibility; everything
downstream receives an explicit ``y`` vector instead of a frame that happens to
carry ground truth.

Categorical columns are expanded to 0/1 indicators from the vocabulary observed
in **training data only**, so a currency or payment format that appears for the
first time in validation or test cannot widen the matrix or shift column
positions. Unseen values land in no indicator at all, which is the honest
encoding of "never seen during fitting".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from aml import paths
from aml.splits import SPLIT_NAMES

#: Columns carried alongside the matrix for auditing and alerting, never as inputs.
IDENTITY_COLUMNS = ("transaction_id", "row_id", "timestamp", "from_account_id", "to_account_id")

#: Columns expanded into indicator features, with the vocabulary taken from train.
CATEGORICAL_COLUMNS = ("payment_format", "payment_currency", "receiving_currency")

#: Columns that are already 0/1 and only need a cast.
BOOLEAN_COLUMNS = ("is_self_transfer", "is_cross_currency")


@dataclass(frozen=True)
class ModelDataset:
    """One split, ready for a model."""

    split: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    transaction_ids: list[str]
    timestamps: list
    from_account_ids: list[str]
    to_account_ids: list[str]
    categories: dict[str, list[str]] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def positive_count(self) -> int:
        return int(self.y.sum())

    @property
    def positive_rate(self) -> float:
        return self.positive_count / self.n_rows if self.n_rows else 0.0


def _numeric_feature_columns(features: pl.LazyFrame) -> list[str]:
    schema = features.collect_schema()
    return [
        name
        for name, dtype in schema.items()
        if name not in IDENTITY_COLUMNS
        and name not in CATEGORICAL_COLUMNS
        and name not in BOOLEAN_COLUMNS
        and dtype.is_numeric()
    ]


def learn_categories(dataset_dir: Path) -> dict[str, list[str]]:
    """Collect each categorical column's vocabulary from the training split.

    Taken from train alone: a value first seen in validation or test must not
    add a column, or the matrices would not line up and the model would be
    reading a different feature at each position.
    """
    dataset_dir = Path(dataset_dir)
    train_ids = (
        pl.scan_parquet(dataset_dir / "splits.parquet")
        .filter(pl.col("split") == "train")
        .select("transaction_id")
    )
    train_rows = (
        pl.scan_parquet(dataset_dir / "features.parquet")
        .join(train_ids, on="transaction_id", how="semi")
        .select(CATEGORICAL_COLUMNS)
        .collect()
    )
    return {
        column: sorted(v for v in train_rows[column].unique().to_list() if v is not None)
        for column in CATEGORICAL_COLUMNS
    }


def load_split(
    dataset_dir: Path,
    split: str,
    categories: dict[str, list[str]] | None = None,
) -> ModelDataset:
    """Load one split as a dense float32 matrix plus its label vector.

    ``categories`` should come from :func:`learn_categories` and be shared
    across every split of a run; it is derived here when omitted, which is only
    convenient for loading train itself.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}; expected one of {', '.join(SPLIT_NAMES)}")

    dataset_dir = Path(dataset_dir)
    categories = categories if categories is not None else learn_categories(dataset_dir)

    wanted = (
        pl.scan_parquet(dataset_dir / "splits.parquet")
        .filter(pl.col("split") == split)
        .select("transaction_id")
    )
    features = (
        pl.scan_parquet(dataset_dir / "features.parquet")
        .join(wanted, on="transaction_id", how="semi")
        .sort("timestamp", "row_id")
    )

    numeric = _numeric_feature_columns(features)
    indicators = {
        f"{column}={value}": (pl.col(column) == value).cast(pl.Float32)
        for column in CATEGORICAL_COLUMNS
        for value in categories[column]
    }

    frame = features.select(
        *IDENTITY_COLUMNS,
        *[pl.col(c).cast(pl.Float32) for c in numeric],
        *[pl.col(c).cast(pl.Float32).alias(c) for c in BOOLEAN_COLUMNS],
        **indicators,
    ).collect()

    labels = pl.scan_parquet(paths.labels_path(dataset_dir)).collect()
    labelled = frame.select("transaction_id").join(labels, on="transaction_id", how="left")
    missing = int(labelled["is_laundering"].null_count())
    if missing:
        raise ValueError(
            f"{missing} of {frame.height} transactions in split {split!r} have no label; "
            "the label table does not cover the feature table"
        )

    feature_names = [*numeric, *BOOLEAN_COLUMNS, *indicators]
    return ModelDataset(
        split=split,
        X=frame.select(feature_names).to_numpy().astype(np.float32, copy=False),
        y=labelled["is_laundering"].to_numpy().astype(np.int8, copy=False),
        feature_names=feature_names,
        transaction_ids=frame["transaction_id"].to_list(),
        timestamps=frame["timestamp"].to_list(),
        from_account_ids=frame["from_account_id"].to_list(),
        to_account_ids=frame["to_account_id"].to_list(),
        categories=categories,
    )
