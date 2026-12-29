"""Model persistence and per-transaction SHAP explanations.

Phase 3 exposes a ``get_model_explanation`` tool and Phase 5 cites its output as
evidence, so two things have to be true: a trained model must survive the
process that trained it, and an explanation must be *exact* rather than
approximate. Both shape the design here.

**Explanations are computed per row, on demand, never in bulk.** Exact SHAP for
5.08M transactions is neither affordable nor useful — an investigation needs the
handful of transactions that triggered one alert. ``explain_rows`` therefore
takes the rows you ask about and nothing else.

**Only tree models are explained.** ``TreeExplainer`` is exact for gradient
boosted trees; a linear model would need a different explainer with different
guarantees, and quietly substituting one would put approximate numbers into a
report that presents them as fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aml.detection.models import LightGBMModel, Model, XGBoostModel

#: Contributions returned per row when the caller does not say.
DEFAULT_TOP_N = 10


@dataclass(frozen=True)
class Contribution:
    """One feature's signed contribution to one prediction.

    ``feature_value`` is ``None`` when the feature was missing for this row.
    Missingness is normal — 8.6% of transactions are an account's first observed
    event, and trees consume NaN natively — but it must not be *rendered* as
    ``nan``: these contributions are quoted in investigation reports, where
    "z-score: nan" is not a defensible statement.
    """

    feature: str
    value: float
    feature_value: float | None

    @property
    def is_missing(self) -> bool:
        return self.feature_value is None

    @property
    def direction(self) -> str:
        return "increases risk" if self.value > 0 else "decreases risk"

    def describe_value(self) -> str:
        """Human-readable value, for a report or a table."""
        if self.feature_value is None:
            return "not available"
        return f"{self.feature_value:,.4f}"


@dataclass(frozen=True)
class RowExplanation:
    """Why one transaction scored as it did.

    ``base_value`` plus every contribution equals ``margin`` — the log-odds the
    model produced. The additivity is what makes the parts quotable: a finding
    that cites one contribution is citing a real share of a real total.
    """

    base_value: float
    margin: float
    contributions: list[Contribution]

    @property
    def top_feature(self) -> str | None:
        return self.contributions[0].feature if self.contributions else None


def _booster_of(model: Model):
    """The underlying tree ensemble, or None for a non-tree model."""
    if isinstance(model, XGBoostModel | LightGBMModel):
        return model._model  # noqa: SLF001 - the wrapper owns this estimator
    return None


@dataclass(frozen=True)
class ModelBundle:
    """A fitted model together with the encoding it was trained against.

    The encoding travels *with* the model. Otherwise a consumer — the MCP
    server, say — has to re-derive the categorical vocabulary from the training
    split, which couples a read-only evidence server to files it has no business
    reading and silently breaks if the split file moves or the data changes.
    """

    model: Model
    feature_names: list[str]
    categories: dict[str, list[str]]

    @property
    def name(self) -> str:
        return self.model.name


def save_model(
    model: Model,
    out_dir: Path,
    dataset: str,
    seed: int,
    feature_names: list[str] | None = None,
    categories: dict[str, list[str]] | None = None,
) -> Path:
    """Persist a fitted model, with its encoding, for later scoring."""
    import joblib

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{dataset}-{model.name}-seed{seed}.joblib"
    joblib.dump(
        ModelBundle(
            model=model,
            feature_names=list(feature_names or []),
            categories=dict(categories or {}),
        ),
        path,
    )
    return path


def load_bundle(path: Path) -> ModelBundle:
    """Load a model and its encoding."""
    import joblib

    loaded = joblib.load(Path(path))
    if isinstance(loaded, ModelBundle):
        return loaded
    # A bare model from an older artifact: usable for scoring, but it cannot
    # say how its matrix was encoded.
    return ModelBundle(model=loaded, feature_names=[], categories={})


def load_model(path: Path) -> Model:
    """Load just the fitted model saved by :func:`save_model`."""
    return load_bundle(path).model


def explain_rows(
    model: Model,
    X: np.ndarray,
    feature_names: list[str],
    top_n: int = DEFAULT_TOP_N,
) -> list[RowExplanation]:
    """Exact SHAP contributions for each row of ``X``.

    Raises for non-tree models rather than falling back to an approximate
    explainer, because the output is cited as evidence downstream.
    """
    booster = _booster_of(model)
    if booster is None:
        raise NotImplementedError(
            f"{model.name} is not a tree model; exact SHAP explanations are only "
            "available for xgboost and lightgbm. Use feature_importance() for a "
            "global view of a linear model instead."
        )

    import shap

    explainer = shap.TreeExplainer(booster)
    values = np.asarray(explainer.shap_values(X))
    base = explainer.expected_value
    # Binary classifiers may report per-class values or a single vector; take
    # the positive class either way.
    if values.ndim == 3:
        values = values[:, :, -1]
    if isinstance(base, np.ndarray | list):
        base = float(np.asarray(base).ravel()[-1])

    explanations: list[RowExplanation] = []
    for row_index in range(X.shape[0]):
        row = values[row_index]
        order = np.argsort(-np.abs(row))
        contributions = [
            Contribution(
                feature=feature_names[i],
                value=float(row[i]),
                feature_value=(
                    None
                    if not np.isfinite(X[row_index, i])
                    else float(X[row_index, i])
                ),
            )
            for i in order[:top_n]
        ]
        explanations.append(
            RowExplanation(
                base_value=float(base),
                margin=float(base) + float(np.sum(row)),
                contributions=contributions,
            )
        )
    return explanations
