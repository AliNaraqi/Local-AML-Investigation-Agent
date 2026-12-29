"""The models compared in Phase 2, behind one small interface.

Three estimators, in increasing capacity: logistic regression as the floor that
says how much of the problem is linear, then XGBoost and LightGBM as the
gradient-boosted tabular models the AMLworld paper benchmarks.

Class imbalance is **not** handled by reweighting, which is the opposite of
what the plan assumed and was settled by measurement on the validation split:

===========================  ======  =========
config                           AP    ROC-AUC
===========================  ======  =========
lightgbm, scale_pos_weight   0.0291     0.8714
lightgbm, unweighted         0.6054     0.9849
xgboost, scale_pos_weight    0.5890     0.9793
xgboost, unweighted          0.6124     0.9848
===========================  ======  =========

At a 0.075% positive rate a balancing weight is about 1325, which equalises the
two classes' total gradient mass and drives the ensemble to enormous margins.
For LightGBM the sigmoid then saturates — 1M test scores collapsed to 10,690
distinct values with 52,057 tied at exactly 1.0 — and a tie block containing
both classes cannot be ranked or thresholded at all. Weighting is therefore
available but off by default, and :func:`Model.predict_scores` callers can rely
on scores that still discriminate at the top of the ranking.

Resampling is not offered at all: it would change the prevalence the model sees
and therefore the calibration of its scores, and the point of Phase 2 is to pick
a threshold on a split whose prevalence matches reality.

Every preprocessing step that learns anything — the imputer's medians, the
scaler's means — is fitted inside ``fit`` on training data alone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

MODEL_NAMES = ("logistic_regression", "xgboost", "lightgbm")

#: ``none`` leaves the natural prevalence alone; ``balanced`` equalises the two
#: classes' gradient mass. See the module docstring for why ``none`` is default.
CLASS_WEIGHTING_SCHEMES = ("none", "balanced")


def class_weight_for(
    n_positive: int, n_negative: int, scheme: str = "balanced"
) -> float:
    """Positive-class weight: negatives per positive, or 1.0 for no weighting.

    At HI-Small's ~0.075% prevalence the balanced weight is about 1325. That is
    large enough to distort the fit rather than merely correct it — see the
    module docstring.
    """
    if scheme not in CLASS_WEIGHTING_SCHEMES:
        raise ValueError(
            f"unknown class_weighting {scheme!r}; "
            f"expected one of {', '.join(CLASS_WEIGHTING_SCHEMES)}"
        )
    if scheme == "none" or n_positive <= 0:
        return 1.0
    return n_negative / n_positive


class Model(ABC):
    """Fit on a float32 matrix, score in [0, 1]."""

    name: str

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> Model: ...

    @abstractmethod
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Probability that each row is laundering."""

    @abstractmethod
    def feature_importance(self, feature_names: list[str]) -> dict[str, float]: ...

    @property
    @abstractmethod
    def params(self) -> dict: ...


class LogisticRegressionModel(Model):
    """Linear baseline: imputation, scaling and a weighted logistic fit.

    The pipeline matters as much as the estimator. Trees take NaN natively, but
    a linear model cannot, so missing values — 8.6% of rows have no account
    history at all — are median-imputed with an explicit missingness indicator
    per column. Dropping or zero-filling them would silently recode "this
    account is new" as "this account is average".
    """

    name = "logistic_regression"

    def __init__(self, class_weight: float, seed: int, max_iter: int = 200):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        self._class_weight = class_weight
        self._seed = seed
        self._max_iter = max_iter
        self._pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=max_iter,
                        class_weight={0: 1.0, 1: class_weight},
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionModel:
        self._pipeline.fit(X, y)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return self._pipeline.predict_proba(X)[:, 1]

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        """Absolute standardized coefficients.

        Only the first ``len(feature_names)`` columns are reported: the imputer
        appends a missingness indicator per column with a missing value, and
        those are diagnostics rather than features the caller named.
        """
        coefficients = np.abs(self._pipeline.named_steps["model"].coef_[0])
        return {name: float(coefficients[i]) for i, name in enumerate(feature_names)}

    @property
    def params(self) -> dict:
        return {
            "solver": "lbfgs",
            "max_iter": self._max_iter,
            "class_weight_positive": self._class_weight,
            "seed": self._seed,
            "imputation": "median+indicator",
            "scaling": "standard",
        }


class XGBoostModel(Model):
    """Gradient-boosted trees; the paper's strongest non-graph baseline."""

    name = "xgboost"

    def __init__(self, class_weight: float, seed: int, **overrides):
        import xgboost as xgb

        self._settings = {
            "n_estimators": 400,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_lambda": 1.0,
            "scale_pos_weight": class_weight,
            "objective": "binary:logistic",
            # Ranking quality under imbalance is what matters, not log loss.
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
            **overrides,
        }
        self._model = xgb.XGBClassifier(**self._settings)

    def fit(self, X: np.ndarray, y: np.ndarray) -> XGBoostModel:
        self._model.fit(X, y, verbose=False)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        # strict: a length mismatch means these names do not describe this
        # matrix, which would silently mislabel every importance below it.
        return {
            name: float(value)
            for name, value in zip(
                feature_names, self._model.feature_importances_, strict=True
            )
        }

    @property
    def params(self) -> dict:
        return dict(self._settings)


class LightGBMModel(Model):
    """LightGBM; leaf-wise growth, usually the fastest of the three here."""

    name = "lightgbm"

    def __init__(self, class_weight: float, seed: int, **overrides):
        import lightgbm as lgb

        self._settings = {
            "n_estimators": 400,
            "num_leaves": 63,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "min_child_samples": 50,
            "reg_lambda": 1.0,
            "scale_pos_weight": class_weight,
            "objective": "binary",
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
            **overrides,
        }
        self._model = lgb.LGBMClassifier(**self._settings)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LightGBMModel:
        self._model.fit(X, y)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        # strict: a length mismatch means these names do not describe this
        # matrix, which would silently mislabel every importance below it.
        return {
            name: float(value)
            for name, value in zip(
                feature_names, self._model.feature_importances_, strict=True
            )
        }

    @property
    def params(self) -> dict:
        return dict(self._settings)


def build_model(
    name: str,
    n_positive: int,
    n_negative: int,
    seed: int,
    class_weighting: str = "none",
    **overrides,
) -> Model:
    """Construct a model by name, with any class weighting already applied."""
    weight = class_weight_for(n_positive, n_negative, scheme=class_weighting)
    if name == "logistic_regression":
        return LogisticRegressionModel(class_weight=weight, seed=seed, **overrides)
    if name == "xgboost":
        return XGBoostModel(class_weight=weight, seed=seed, **overrides)
    if name == "lightgbm":
        return LightGBMModel(class_weight=weight, seed=seed, **overrides)
    raise ValueError(f"unknown model {name!r}; expected one of {', '.join(MODEL_NAMES)}")
