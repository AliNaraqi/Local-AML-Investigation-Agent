"""The class-weighting finding, pinned at AMLworld's actual imbalance.

Marked ``slow``: it needs ~200k rows for the balancing weight to reach the
magnitude (~1300) at which it distorts the fit. At the 4,000-row scale of the
unit fixtures the weight is only ~99 and nothing goes wrong, so a fast test
here would assert the fixture rather than the finding.
"""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from aml.detection.models import build_model

pytestmark = pytest.mark.slow

#: HI-Small's train split: 3,047,216 rows at 0.0754% positive. Scaled down to
#: keep the test under a minute while preserving the prevalence that matters.
_N_ROWS = 200_000
_POSITIVE_RATE = 0.00075


@pytest.fixture(scope="module")
def realistic():
    rng = np.random.default_rng(0)
    n_positive = int(_N_ROWS * _POSITIVE_RATE)
    y = np.zeros(_N_ROWS, dtype=np.int8)
    y[:n_positive] = 1
    X = rng.normal(size=(_N_ROWS, 8)).astype(np.float32)
    X[y == 1] += 1.2  # detectable, but genuinely overlapping
    shuffle = rng.permutation(_N_ROWS)
    return X[shuffle], y[shuffle]


def _fit(name: str, scheme: str, X, y):
    model = build_model(
        name,
        n_positive=int(y.sum()),
        n_negative=int((y == 0).sum()),
        seed=0,
        class_weighting=scheme,
    )
    return model.fit(X, y).predict_scores(X)


def test_the_balancing_weight_is_large_enough_to_matter(realistic):
    _, y = realistic
    from aml.detection.models import class_weight_for

    weight = class_weight_for(int(y.sum()), int((y == 0).sum()), scheme="balanced")
    assert weight > 1_000, "fixture no longer reproduces the real imbalance"


def test_balanced_weighting_destroys_lightgbm_ranking(realistic):
    X, y = realistic
    unweighted = average_precision_score(y, _fit("lightgbm", "none", X, y))
    weighted = average_precision_score(y, _fit("lightgbm", "balanced", X, y))
    assert unweighted > weighted
    # On the real validation split this gap was 0.6054 vs 0.0291.
    assert unweighted > weighted * 2


def test_balanced_weighting_saturates_lightgbm_scores(realistic):
    X, y = realistic
    weighted = _fit("lightgbm", "balanced", X, y)
    unweighted = _fit("lightgbm", "none", X, y)
    assert int(np.sum(weighted == 1.0)) > int(np.sum(unweighted == 1.0))
    assert len(np.unique(unweighted)) > len(np.unique(weighted))


def test_the_shipped_lightgbm_default_is_the_better_configuration(realistic):
    """Whatever the default becomes, it must beat weighting here.

    LightGBM only. XGBoost's degradation on the real validation split was real
    but modest (AP 0.6124 unweighted vs 0.5890 weighted), and it does not
    reproduce on synthetic Gaussian features — asserting it here would pin the
    fixture's behaviour rather than the finding's.
    """
    X, y = realistic
    default = average_precision_score(
        y,
        build_model("lightgbm", n_positive=int(y.sum()), n_negative=int((y == 0).sum()), seed=0)
        .fit(X, y)
        .predict_scores(X),
    )
    weighted = average_precision_score(y, _fit("lightgbm", "balanced", X, y))
    assert default >= weighted
