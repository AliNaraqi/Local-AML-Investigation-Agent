"""Default on-disk layout, overridable by environment variable."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def raw_dir() -> Path:
    """Where the downloaded AMLworld CSVs live."""
    return Path(os.environ.get("AML_RAW_DIR", PROJECT_ROOT / "archive"))


def processed_dir() -> Path:
    """Where ingested Parquet is written."""
    return Path(os.environ.get("AML_PROCESSED_DIR", PROJECT_ROOT / "data" / "processed"))


def labels_path(dataset_dir: Path) -> Path:
    """The label table for an ingested dataset directory.

    Labels live in a *sibling* of the dataset directory
    (``processed/labels/<dataset>/``) rather than inside it, so that walking or
    globbing the dataset directory cannot reach ground truth.
    """
    dataset_dir = Path(dataset_dir)
    return dataset_dir.parent / "labels" / dataset_dir.name / "transaction_labels.parquet"


def patterns_path(dataset_dir: Path) -> Path:
    """The typology-annotation table, likewise a sibling of the dataset dir."""
    dataset_dir = Path(dataset_dir)
    return (
        dataset_dir.parent / "evaluation" / dataset_dir.name / "laundering_patterns.parquet"
    )
