"""Model registry: construction, fitting, scoring."""

import numpy as np
import pytest

from aml.detection.models import MODEL_NAMES, build_model, class_weight_for


@pytest.fixture
def imbalanced():
    rng = np.random.default_rng(0)
    n = 600
    y = np.zeros(n, dtype=np.int8)
    y[:30] = 1
    X = rng.normal(size=(n, 6)).astype(np.float32)
    X[y == 1] += 2.5  # a learnable signal
    return X, y


def test_every_registered_model_fits_and_scores(imbalanced):
    X, y = imbalanced
    for name in MODEL_NAMES:
        model = build_model(name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
        model.fit(X, y)
        scores = model.predict_scores(X)
        assert scores.shape == (len(y),)
        assert np.all((scores >= 0) & (scores <= 1)), name


def test_scores_separate_the_classes_on_a_learnable_signal(imbalanced):
    X, y = imbalanced
    for name in MODEL_NAMES:
        model = build_model(name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
        model.fit(X, y)
        scores = model.predict_scores(X)
        assert scores[y == 1].mean() > scores[y == 0].mean(), name


def test_class_weight_is_the_negative_to_positive_ratio():
    assert class_weight_for(n_positive=100, n_negative=10_000) == pytest.approx(100.0)


def test_class_weight_is_one_when_there_are_no_positives():
    """Guards against a divide-by-zero on a degenerate split."""
    assert class_weight_for(n_positive=0, n_negative=10) == 1.0


def test_models_are_reproducible_across_seeds(imbalanced):
    X, y = imbalanced
    kwargs = {"n_positive": int(y.sum()), "n_negative": int((y == 0).sum())}
    for name in MODEL_NAMES:
        a = build_model(name, seed=7, **kwargs)
        b = build_model(name, seed=7, **kwargs)
        a.fit(X, y)
        b.fit(X, y)
        np.testing.assert_allclose(a.predict_scores(X), b.predict_scores(X), rtol=1e-6)


def test_linear_model_handles_nulls_via_imputation(imbalanced):
    """Trees take NaN natively; logistic regression would otherwise crash."""
    X, y = imbalanced
    X = X.copy()
    X[:50, 0] = np.nan
    model = build_model(
        "logistic_regression", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
    )
    model.fit(X, y)
    assert np.all(np.isfinite(model.predict_scores(X)))


def test_tree_models_accept_nulls_without_imputation(imbalanced):
    X, y = imbalanced
    X = X.copy()
    X[:50, 0] = np.nan
    for name in ("xgboost", "lightgbm"):
        model = build_model(
            name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
        )
        model.fit(X, y)
        assert np.all(np.isfinite(model.predict_scores(X)))


def test_rejects_an_unknown_model_name():
    with pytest.raises(ValueError, match="model"):
        build_model("random_forest", n_positive=1, n_negative=1, seed=0)


def test_reports_feature_importance_where_available(imbalanced):
    X, y = imbalanced
    names = [f"f{i}" for i in range(X.shape[1])]
    for name in MODEL_NAMES:
        model = build_model(
            name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
        )
        model.fit(X, y)
        importance = model.feature_importance(names)
        assert set(importance) == set(names), name


# --- regressions from the Phase 2 weighting investigation -------------------


def test_weighting_is_off_by_default(imbalanced):
    """Measured on validation: aggressive weighting cost LightGBM almost all of
    its ranking quality (AP 0.0291 vs 0.6054) and cost XGBoost some too.
    """
    X, y = imbalanced
    model = build_model(
        "lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
    )
    assert model.params["scale_pos_weight"] == 1.0


def test_balanced_weighting_can_be_requested_explicitly(imbalanced):
    X, y = imbalanced
    model = build_model(
        "lightgbm",
        n_positive=int(y.sum()),
        n_negative=int((y == 0).sum()),
        seed=0,
        class_weighting="balanced",
    )
    assert model.params["scale_pos_weight"] == pytest.approx(19.0)


def test_rejects_an_unknown_weighting_scheme(imbalanced):
    X, y = imbalanced
    with pytest.raises(ValueError, match="class_weighting"):
        build_model("lightgbm", n_positive=1, n_negative=1, seed=0, class_weighting="smote")


@pytest.fixture
def overlapping():
    """Classes that genuinely overlap, as real AML data does.

    The `imbalanced` fixture is trivially separable, so saturating to 1.0 there
    is correct behaviour and tells us nothing. Saturation only indicates a bug
    when the model cannot in fact be certain.
    """
    rng = np.random.default_rng(0)
    n = 4_000
    y = np.zeros(n, dtype=np.int8)
    y[: n // 100] = 1
    X = rng.normal(size=(n, 6)).astype(np.float32)
    X[y == 1] += 0.8  # overlapping, not separable
    return X, y


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_scores_do_not_saturate_into_ties(overlapping, name):
    """Saturated probabilities destroy ranking even when the margins are fine.

    Weighted LightGBM collapsed 1M test scores into 10,690 distinct values with
    52,057 tied at exactly 1.0 — and a tie block holding both classes cannot be
    ranked or thresholded, however good the underlying model is.
    """
    X, y = overlapping
    model = build_model(
        name, n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0
    )
    model.fit(X, y)
    scores = model.predict_scores(X)
    tied_at_top = int(np.sum(scores == scores.max()))
    assert tied_at_top < len(scores) * 0.02, f"{name}: {tied_at_top} rows tied at the maximum"
    assert len(np.unique(scores)) > len(scores) * 0.5, f"{name}: too few distinct scores"


@pytest.mark.parametrize("name", ("xgboost", "lightgbm"))
def test_balanced_weighting_is_what_saturates_the_scores(overlapping, name):
    """Pins the *mechanism*, which a fixture can show: weighting drives margins
    up and ties scores at the ceiling.

    The resulting AP loss was measured on the real validation split (LightGBM
    0.6054 -> 0.0291, XGBoost 0.6124 -> 0.5890) and is recorded in the module
    docstring and docs/decisions.md. It is not asserted here: on 4,000 synthetic
    rows the margins never grow enough for XGBoost to lose ranking quality, so a
    fixture-scale assertion would be testing the fixture, not the finding.
    """
    X, y = overlapping
    kwargs = {"n_positive": int(y.sum()), "n_negative": int((y == 0).sum()), "seed": 0}
    unweighted = build_model(name, class_weighting="none", **kwargs).fit(X, y)
    weighted = build_model(name, class_weighting="balanced", **kwargs).fit(X, y)

    assert int(np.sum(unweighted.predict_scores(X) == 1.0)) <= int(
        np.sum(weighted.predict_scores(X) == 1.0)
    )
