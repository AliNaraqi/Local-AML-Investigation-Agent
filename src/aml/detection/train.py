"""Train, threshold, evaluate — one model, one reproducible run.

The protocol is fixed and deliberately boring, because the whole value of a
benchmark comparison is that nothing leaked into it:

1. Fit on **train** only. Every learned preprocessing step is inside the model.
2. Choose the operating threshold on **validation** only.
3. Evaluate **test** once, at that frozen threshold.

Test is touched exactly once per run, after the threshold is fixed. Anything
else — picking a threshold that happens to look good on test, comparing several
and reporting the best — turns the test split into a second validation set and
the headline F1 into a number that cannot be reproduced on new data.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aml.detection.dataset import ModelDataset, learn_categories, load_split
from aml.detection.metrics import ScoreEvaluation, evaluate_scores
from aml.detection.models import build_model
from aml.detection.threshold import select_threshold

#: MLflow experiment every detection run is recorded under.
EXPERIMENT_NAME = "aml-detection"

#: How many top features to record. The full vector is logged as an artifact.
_TOP_FEATURES = 25


@dataclass(frozen=True)
class TrainingRun:
    """Everything one model's run produced."""

    model_name: str
    seed: int
    dataset_dir: str
    threshold: float
    threshold_objective: str
    threshold_unreachable: bool
    params: dict
    feature_count: int
    train_rows: int
    train_positives: int
    validation: dict
    test: dict
    top_features: dict[str, float] = field(default_factory=dict)
    fit_seconds: float = 0.0
    finished_at: str = ""


def _evaluation_dict(result: ScoreEvaluation) -> dict:
    payload = asdict(result)
    payload["precision_at_k"] = {str(k): v for k, v in result.precision_at_k.items()}
    return payload


def train_one(
    dataset_dir: Path,
    model_name: str,
    seed: int = 0,
    objective: str = "f1",
    min_precision: float = 0.0,
    max_flagged: int | None = None,
    splits: dict[str, ModelDataset] | None = None,
    **model_overrides,
) -> tuple[TrainingRun, dict[str, np.ndarray], object]:
    """Run the full protocol for one model, returning its run and its scores.

    Scores are returned for validation as well as test. Account-level alerting
    (:mod:`aml.detection.alerts`) has its own aggregation choice and its own
    threshold, and those must be selected on validation exactly as the
    transaction threshold was — which is impossible if only test scores survive.

    ``splits`` lets several models share one load of the matrices, which saves
    re-reading and re-encoding 5M rows per model.
    """
    dataset_dir = Path(dataset_dir)
    if splits is None:
        categories = learn_categories(dataset_dir)
        splits = {
            name: load_split(dataset_dir, name, categories=categories)
            for name in ("train", "validation", "test")
        }
    train, validation, test = splits["train"], splits["validation"], splits["test"]

    model = build_model(
        model_name,
        n_positive=train.positive_count,
        n_negative=train.n_rows - train.positive_count,
        seed=seed,
        **model_overrides,
    )
    started = time.perf_counter()
    model.fit(train.X, train.y)
    fit_seconds = time.perf_counter() - started

    # Threshold on validation, then freeze. Test is scored but not consulted
    # until the threshold is already decided.
    validation_scores = model.predict_scores(validation.X)
    sweep = select_threshold(
        validation.y,
        validation_scores,
        objective=objective,
        min_precision=min_precision,
        max_flagged=max_flagged,
    )
    validation_result = evaluate_scores(
        validation.y, validation_scores, threshold=sweep.threshold
    )
    test_scores = model.predict_scores(test.X)
    test_result = evaluate_scores(test.y, test_scores, threshold=sweep.threshold)

    importance = model.feature_importance(train.feature_names)
    top = dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:_TOP_FEATURES])

    run = TrainingRun(
        model_name=model_name,
        seed=seed,
        dataset_dir=str(dataset_dir),
        threshold=sweep.threshold,
        threshold_objective=objective,
        threshold_unreachable=sweep.unreachable,
        params=model.params,
        feature_count=len(train.feature_names),
        train_rows=train.n_rows,
        train_positives=train.positive_count,
        validation=_evaluation_dict(validation_result),
        test=_evaluation_dict(test_result),
        top_features=top,
        fit_seconds=fit_seconds,
        finished_at=datetime.now(UTC).isoformat(),
    )
    return run, {"validation": validation_scores, "test": test_scores}, model


@dataclass(frozen=True)
class MlflowLogResult:
    """Outcome of logging one run. ``error`` is set when nothing was recorded."""

    run_id: str | None = None
    error: str | None = None

    @property
    def logged(self) -> bool:
        return self.run_id is not None


def log_to_mlflow(run: TrainingRun, tracking_dir: Path) -> MlflowLogResult:
    """Record one run in a local MLflow store.

    SQLite backend with a local artifact directory: no tracking server, no
    cloud endpoint, nothing that needs network access. (MLflow's plain
    filesystem backend now raises on use — it is in maintenance mode — so the
    database backend is the supported local option, and the plan already calls
    for SQLite elsewhere.)

    Logging never fails a run: a fit on 5M rows costs minutes, and losing it
    because a metrics store was unwritable would be absurd. But a swallowed
    error is how a logging bug survives for weeks, so the reason is returned
    rather than discarded, and the caller prints it.
    """
    try:
        import mlflow
    except ImportError:
        return MlflowLogResult(error="mlflow is not installed")

    try:
        tracking_dir = Path(tracking_dir).resolve()
        tracking_dir.mkdir(parents=True, exist_ok=True)
        artifacts = tracking_dir / "artifacts"
        artifacts.mkdir(exist_ok=True)

        mlflow.set_tracking_uri(f"sqlite:///{tracking_dir / 'mlflow.db'}")
        _ensure_experiment(mlflow, EXPERIMENT_NAME, artifacts)
        return MlflowLogResult(run_id=_log_run(mlflow, run))
    except Exception as exc:  # noqa: BLE001 - observability must never break training
        return MlflowLogResult(error=f"{type(exc).__name__}: {exc}")


def _ensure_experiment(mlflow, name: str, artifacts: Path) -> None:
    """Create the experiment with a local artifact root, or reuse it.

    ``set_experiment`` cannot set an artifact location, so a first run has to
    create the experiment explicitly or artifacts land in MLflow's default
    directory instead of this project's.
    """
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(name)


def _log_run(mlflow, run: TrainingRun) -> str:
    with mlflow.start_run(run_name=f"{run.model_name}-seed{run.seed}") as active:
        mlflow.log_params(
            {
                "model": run.model_name,
                "seed": run.seed,
                "feature_count": run.feature_count,
                "train_rows": run.train_rows,
                "train_positives": run.train_positives,
                "threshold_objective": run.threshold_objective,
                **{f"param_{k}": v for k, v in run.params.items()},
            }
        )
        mlflow.log_metrics(
            {
                "threshold": run.threshold,
                "fit_seconds": run.fit_seconds,
                **{f"val_{k}": v for k, v in _flat_metrics(run.validation).items()},
                **{f"test_{k}": v for k, v in _flat_metrics(run.test).items()},
            }
        )
        mlflow.log_dict(asdict(run), "run.json")
        return active.info.run_id


def _flat_metrics(evaluation: dict) -> dict[str, float]:
    """Flatten one evaluation into scalar metrics MLflow can store."""
    flat = {
        "roc_auc": evaluation["roc_auc"],
        "average_precision": evaluation["average_precision"],
        "positive_rate": evaluation["positive_rate"],
    }
    flat.update({k: v for k, v in evaluation["at_threshold"].items() if isinstance(v, int | float)})
    flat.update({f"precision_at_{k}": v for k, v in evaluation["precision_at_k"].items()})
    return flat


def write_run(run: TrainingRun, out_dir: Path) -> Path:
    """Persist a run as JSON beside the model outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run.model_name}-seed{run.seed}.json"
    path.write_text(json.dumps(asdict(run), indent=2, default=str) + "\n")
    return path
