"""Model persistence and SHAP explanations."""

from pathlib import Path

import numpy as np
import pytest

from aml.detection.explain import (
    explain_rows,
    load_model,
    save_model,
)
from aml.detection.models import MODEL_NAMES, build_model


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    n = 500
    y = np.zeros(n, dtype=np.int8)
    y[:25] = 1
    X = rng.normal(size=(n, 5)).astype(np.float32)
    X[y == 1, 0] += 3.0  # feature 0 carries the signal
    names = [f"f{i}" for i in range(5)]
    return X, y, names


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_a_saved_model_scores_identically_after_loading(fitted, tmp_path: Path, name):
    """Phase 3 serves explanations from disk, so round-tripping must be exact."""
    X, y, _ = fitted
    model = build_model(name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)

    path = save_model(model, tmp_path / "models", dataset="HI-Small", seed=0)
    assert path.exists()

    restored = load_model(path)
    np.testing.assert_allclose(restored.predict_scores(X), model.predict_scores(X), rtol=1e-9)


def test_saved_model_records_its_name(fitted, tmp_path: Path):
    X, y, _ = fitted
    model = build_model("lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)
    restored = load_model(save_model(model, tmp_path / "models", dataset="HI-Small", seed=0))
    assert restored.name == "lightgbm"


@pytest.mark.parametrize("name", ("xgboost", "lightgbm"))
def test_explanations_attribute_the_signal_to_the_right_feature(fitted, name):
    X, y, names = fitted
    model = build_model(name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)

    positives = X[y == 1][:5]
    explanations = explain_rows(model, positives, names)
    assert len(explanations) == 5
    for row in explanations:
        top = max(row.contributions, key=lambda c: abs(c.value))
        assert top.feature == "f0", row.contributions


def test_contributions_are_sorted_by_absolute_influence(fitted):
    X, y, names = fitted
    model = build_model("lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)

    row = explain_rows(model, X[y == 1][:1], names)[0]
    magnitudes = [abs(c.value) for c in row.contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_explanations_can_be_limited_to_the_top_features(fitted):
    X, y, names = fitted
    model = build_model("lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)

    row = explain_rows(model, X[:1], names, top_n=2)[0]
    assert len(row.contributions) == 2


def test_each_contribution_carries_the_feature_value_it_explains(fitted):
    """An explanation that says "amount mattered" without the amount is useless."""
    X, y, names = fitted
    model = build_model("lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)

    row = explain_rows(model, X[:1], names, top_n=5)[0]
    by_name = {c.feature: c for c in row.contributions}
    for i, name in enumerate(names):
        assert by_name[name].feature_value == pytest.approx(float(X[0, i]), rel=1e-6)


def test_base_value_plus_contributions_reconstructs_the_margin(fitted):
    """SHAP's additivity: if this breaks, the numbers are not explanations."""
    X, y, names = fitted
    model = build_model("lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
    model.fit(X, y)

    row = explain_rows(model, X[:1], names, top_n=len(names))[0]
    total = row.base_value + sum(c.value for c in row.contributions)
    assert total == pytest.approx(row.margin, rel=1e-4, abs=1e-4)


def test_linear_models_are_refused_rather_than_silently_approximated(fitted):
    """TreeExplainer is exact; a linear model needs a different explainer, and
    quietly returning something else would misattribute evidence in a report.
    """
    X, y, names = fitted
    model = build_model(
        "logistic_regression", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
    )
    model.fit(X, y)
    with pytest.raises(NotImplementedError, match="tree"):
        explain_rows(model, X[:1], names)


def test_a_missing_feature_value_is_reported_as_missing_not_as_nan(fitted):
    """Nulls are legitimate — 8.6% of transactions have no account history, and
    trees consume NaN natively. But an explanation is quoted in an investigation
    report, and "z-score: nan" is not a statement anyone can defend.
    """
    X, y, names = fitted
    X = X.copy()
    X[0, 1] = np.nan
    model = build_model(
        "lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
    )
    model.fit(X, y)

    row = explain_rows(model, X[:1], names, top_n=len(names))[0]
    missing = next(c for c in row.contributions if c.feature == "f1")
    assert missing.feature_value is None
    assert missing.is_missing is True
    assert missing.describe_value() == "not available"

    present = next(c for c in row.contributions if c.feature == "f0")
    assert present.is_missing is False
    assert present.feature_value is not None
