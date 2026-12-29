"""Model matrix assembly — the only place labels are joined to features."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aml.detection.dataset import ModelDataset, load_split
from aml.features.build import build_features
from aml.ingestion.transactions import ingest_transactions
from aml.splits import assign_splits, compute_split_boundaries


@pytest.fixture
def prepared(raw_dir: Path, out_dir: Path) -> Path:
    """An ingested dataset with features and a hand-made 3/1/1 split."""
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    dataset_dir = out_dir / "HI-Small"
    build_features(dataset_dir)

    tx = pl.read_parquet(dataset_dir / "transactions.parquet")
    boundaries = compute_split_boundaries(tx, train_fraction=0.6, validation_fraction=0.2)
    assign_splits(tx.select("transaction_id", "timestamp"), boundaries).select(
        "transaction_id", "split"
    ).write_parquet(dataset_dir / "splits.parquet")
    return dataset_dir


def test_loads_a_named_split_with_features_and_labels(prepared: Path):
    ds = load_split(prepared, "train")
    assert isinstance(ds, ModelDataset)
    assert ds.split == "train"
    assert ds.n_rows == ds.X.shape[0] == len(ds.y) == len(ds.transaction_ids)
    assert ds.n_rows > 0


def test_label_vector_is_binary_int(prepared: Path):
    ds = load_split(prepared, "train")
    assert ds.y.dtype == np.int8
    assert set(np.unique(ds.y)) <= {0, 1}


def test_feature_matrix_excludes_identity_and_label_columns(prepared: Path):
    ds = load_split(prepared, "train")
    for forbidden in ("transaction_id", "row_id", "timestamp", "is_laundering"):
        assert forbidden not in ds.feature_names
    assert not any("launder" in n.lower() for n in ds.feature_names)


def test_account_ids_are_kept_aside_for_alerting_not_as_features(prepared: Path):
    """Account ids are needed to aggregate alerts, but are not model inputs."""
    ds = load_split(prepared, "train")
    assert "from_account_id" not in ds.feature_names
    assert len(ds.from_account_ids) == ds.n_rows
    assert len(ds.to_account_ids) == ds.n_rows


def test_splits_are_disjoint_and_cover_every_transaction(prepared: Path):
    ids = {s: set(load_split(prepared, s).transaction_ids) for s in ("train", "validation", "test")}
    assert not ids["train"] & ids["validation"]
    assert not ids["validation"] & ids["test"]
    total = sum(len(v) for v in ids.values())
    assert total == pl.read_parquet(prepared / "transactions.parquet").height


def test_rows_stay_in_chronological_order_within_a_split(prepared: Path):
    ds = load_split(prepared, "train")
    assert list(ds.timestamps) == sorted(ds.timestamps)


def test_matrix_is_float32_to_halve_memory(prepared: Path):
    """5M x 40 in float64 is 1.6 GB before any model copies it."""
    ds = load_split(prepared, "train")
    assert ds.X.dtype == np.float32


def test_categorical_columns_become_indicator_features(prepared: Path):
    ds = load_split(prepared, "train")
    assert any(n.startswith("payment_format=") for n in ds.feature_names)
    assert any(n.startswith("payment_currency=") for n in ds.feature_names)


def test_rejects_an_unknown_split_name(prepared: Path):
    with pytest.raises(ValueError, match="split"):
        load_split(prepared, "holdout")


def test_fails_loudly_when_a_label_is_missing(prepared: Path, out_dir: Path):
    """A silent inner join would quietly shrink the training set."""
    labels_file = out_dir / "labels" / "HI-Small" / "transaction_labels.parquet"
    pl.read_parquet(labels_file).head(1).write_parquet(labels_file)
    with pytest.raises(ValueError, match="label"):
        load_split(prepared, "train")
