"""The training protocol: fit on train, threshold on validation, test once."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aml.detection.train import train_one, write_run
from aml.features.build import build_features
from aml.ingestion.transactions import ingest_transactions
from aml.splits import assign_splits, compute_split_boundaries

# A fixture dataset big enough that every split holds both classes.
_N = 900


@pytest.fixture
def trainable(tmp_path: Path) -> Path:
    """A synthetic release where amount alone predicts the label."""
    rng = np.random.default_rng(0)
    raw = tmp_path / "archive"
    raw.mkdir()

    rows = []
    for i in range(_N):
        laundering = int(i % 9 == 0)
        amount = rng.uniform(50_000, 90_000) if laundering else rng.uniform(10, 900)
        day = 1 + i // 60
        rows.append(
            f"2022/09/{day:02d} {i % 24:02d}:{i % 60:02d},"
            f"{100 + i % 7},8000{i % 40:05X},{200 + i % 5},9000{i % 37:05X},"
            f"{amount:.2f},US Dollar,{amount:.2f},US Dollar,"
            f"{'ACH' if i % 2 else 'Wire'},{laundering}"
        )
    (raw / "HI-Small_Trans.csv").write_text(
        "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
        "Amount Paid,Payment Currency,Payment Format,Is Laundering\n" + "\n".join(rows) + "\n"
    )

    out = tmp_path / "processed"
    ingest_transactions(raw, out, dataset="HI-Small")
    dataset_dir = out / "HI-Small"
    build_features(dataset_dir)
    tx = pl.read_parquet(dataset_dir / "transactions.parquet")
    boundaries = compute_split_boundaries(tx)
    assign_splits(tx.select("transaction_id", "timestamp"), boundaries).select(
        "transaction_id", "split"
    ).write_parquet(dataset_dir / "splits.parquet")
    return dataset_dir


def test_runs_end_to_end_and_learns_the_signal(trainable: Path):
    run, scores, _ = train_one(trainable, "lightgbm", seed=0)
    assert run.model_name == "lightgbm"
    assert run.train_rows > 0
    assert run.test["roc_auc"] > 0.9
    assert len(scores["test"]) == run.test["n_rows"]
    assert len(scores["validation"]) == run.validation["n_rows"]


def test_the_test_threshold_is_the_one_chosen_on_validation(trainable: Path):
    """The headline figure must come from a threshold test never influenced."""
    run, _, _ = train_one(trainable, "lightgbm", seed=0)
    assert run.test["at_threshold"]["threshold"] == run.threshold
    assert run.validation["at_threshold"]["threshold"] == run.threshold


def test_records_params_seed_and_feature_count_for_reproducibility(trainable: Path):
    run, _, _ = train_one(trainable, "xgboost", seed=3)
    assert run.seed == 3
    assert run.params["random_state"] == 3
    assert run.feature_count > 10
    assert run.finished_at


def test_reports_top_features(trainable: Path):
    run, _, _ = train_one(trainable, "lightgbm", seed=0)
    assert run.top_features
    assert all(v >= 0 for v in run.top_features.values())


def test_runs_are_reproducible_for_a_fixed_seed(trainable: Path):
    first, first_scores, _ = train_one(trainable, "lightgbm", seed=11)
    second, second_scores, _ = train_one(trainable, "lightgbm", seed=11)
    assert first.threshold == second.threshold
    np.testing.assert_allclose(first_scores["test"], second_scores["test"], rtol=1e-6)


def test_a_precision_target_is_honoured_or_flagged(trainable: Path):
    run, _, _ = train_one(
        trainable, "lightgbm", seed=0, objective="recall_at_precision", min_precision=0.9
    )
    assert run.threshold_objective == "recall_at_precision"
    if not run.threshold_unreachable:
        assert run.validation["at_threshold"]["precision"] >= 0.9


def test_write_run_persists_a_readable_record(trainable: Path, tmp_path: Path):
    import json

    run, _, _ = train_one(trainable, "lightgbm", seed=0)
    path = write_run(run, tmp_path / "runs")
    payload = json.loads(path.read_text())
    assert payload["model_name"] == "lightgbm"
    assert payload["test"]["at_threshold"]["threshold"] == run.threshold


def test_mlflow_logging_returns_a_run_id_against_a_local_store(
    trainable: Path, tmp_path: Path
):
    from aml.detection.train import log_to_mlflow

    run, _, _ = train_one(trainable, "lightgbm", seed=0)
    result = log_to_mlflow(run, tmp_path / "mlruns")
    assert result.logged, result.error
    assert result.error is None
    assert (tmp_path / "mlruns" / "mlflow.db").exists()


def test_a_broken_metrics_store_does_not_lose_a_training_run(
    trainable: Path, tmp_path: Path
):
    """Minutes of fitting must not be discarded because logging failed."""
    from aml.detection import train as train_module

    run, _, _ = train_one(trainable, "lightgbm", seed=0)
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("this is a file, so mkdir of a child must fail")

    result = train_module.log_to_mlflow(run, blocker / "mlruns")
    assert not result.logged
    # The reason must survive: a swallowed error is how a logging bug lives
    # for weeks without anyone noticing.
    assert result.error and "NotADirectoryError" in result.error
