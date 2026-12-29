"""Account-level alerting: select on validation, measure on test.

Aggregating transaction scores into account alerts creates a *second* learning
problem — which aggregation, at which threshold — and it gets the same
discipline as the first: both choices are made on validation and then frozen.

The resulting figures are account-level and must never be placed beside the
paper's transaction-level F1. They answer a different question ("of the accounts
we queued for investigation, how many were worth investigating?") about a
different population.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl

from aml.detection.alerts import (
    DEFAULT_WINDOW_DAYS,
    aggregate_account_scores,
    derive_account_labels,
)
from aml.detection.metrics import ThresholdMetrics

#: Aggregations compared on validation. ``max_score`` is the plan's starting
#: point; the top-k mean is steadier for busy accounts where one high score may
#: be noise; the plain mean is the conservative end of the range.
AGGREGATIONS = ("max_score", "top_k_mean_score", "mean_score")

_SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class AccountOperatingPoint:
    """One aggregation and threshold, with what it achieves."""

    aggregation: str
    threshold: float
    metrics: dict
    alerts_per_day: float
    account_windows: int
    positive_account_windows: int


@dataclass(frozen=True)
class AccountEvaluation:
    """The selected operating point and its performance on each split."""

    window_days: int
    selected_aggregation: str
    selected_threshold: float
    validation: dict
    test: dict
    candidates: list[dict] = field(default_factory=list)


def _joined(
    scored: pl.DataFrame, labels: pl.DataFrame, window_days: int, top_k: int
) -> pl.DataFrame:
    """Account-window scores joined to account-window labels, one row each."""
    aggregated = aggregate_account_scores(scored, window_days=window_days, top_k=top_k)
    account_labels = derive_account_labels(scored, labels, window_days=window_days)
    return aggregated.join(account_labels, on=["account_id", "window_index"], how="inner")


def _observed_days(scored: pl.DataFrame) -> float:
    span = scored["timestamp"].max() - scored["timestamp"].min()
    # A split covering part of a day still represents at least one day of work.
    return max(span.total_seconds() / _SECONDS_PER_DAY, 1.0)


def _measure(
    joined: pl.DataFrame, aggregation: str, threshold: float, days: float
) -> AccountOperatingPoint:
    flagged = joined[aggregation] >= threshold
    positive = joined["is_laundering_account"] == 1
    tp = int((flagged & positive).sum())
    fp = int((flagged & ~positive).sum())
    fn = int((~flagged & positive).sum())
    tn = int((~flagged & ~positive).sum())
    metrics = ThresholdMetrics.from_confusion(tp, fp, fn, tn, threshold)
    return AccountOperatingPoint(
        aggregation=aggregation,
        threshold=threshold,
        metrics=asdict(metrics),
        alerts_per_day=(tp + fp) / days,
        account_windows=joined.height,
        positive_account_windows=int(positive.sum()),
    )


def select_account_operating_point(
    validation_scored: pl.DataFrame,
    labels: pl.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
    top_k: int = 3,
    max_alerts_per_day: float | None = None,
    candidate_count: int = 60,
) -> tuple[str, float, list[AccountOperatingPoint]]:
    """Pick the aggregation and threshold that maximise account-level F1.

    ``max_alerts_per_day`` expresses analyst capacity: points above it are
    excluded before the objective is applied, so the chosen operating point is
    one a team could actually work.
    """
    joined = _joined(validation_scored, labels, window_days, top_k)
    days = _observed_days(validation_scored)

    points: list[AccountOperatingPoint] = []
    for aggregation in AGGREGATIONS:
        scores = joined[aggregation]
        # Quantile candidates: alerting thresholds sit far out in the tail, and
        # a uniform grid over [0, 1] spends every step below the useful region.
        quantiles = [i / candidate_count for i in range(candidate_count)]
        thresholds = sorted({float(scores.quantile(q)) for q in quantiles if q > 0})
        points.extend(_measure(joined, aggregation, t, days) for t in thresholds)

    affordable = [
        p
        for p in points
        if max_alerts_per_day is None or p.alerts_per_day <= max_alerts_per_day
    ]
    if not affordable:
        affordable = [min(points, key=lambda p: p.alerts_per_day)]

    best = max(
        affordable,
        key=lambda p: (p.metrics["f1"], p.metrics["precision"], -p.threshold),
    )
    return best.aggregation, best.threshold, points


def evaluate_account_alerts(
    validation_scored: pl.DataFrame,
    test_scored: pl.DataFrame,
    labels: pl.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
    top_k: int = 3,
    max_alerts_per_day: float | None = None,
) -> AccountEvaluation:
    """Select on validation, then measure the frozen choice on test."""
    aggregation, threshold, candidates = select_account_operating_point(
        validation_scored,
        labels,
        window_days=window_days,
        top_k=top_k,
        max_alerts_per_day=max_alerts_per_day,
    )

    validation_point = _measure(
        _joined(validation_scored, labels, window_days, top_k),
        aggregation,
        threshold,
        _observed_days(validation_scored),
    )
    test_point = _measure(
        _joined(test_scored, labels, window_days, top_k),
        aggregation,
        threshold,
        _observed_days(test_scored),
    )
    return AccountEvaluation(
        window_days=window_days,
        selected_aggregation=aggregation,
        selected_threshold=threshold,
        validation=asdict(validation_point),
        test=asdict(test_point),
        candidates=[asdict(c) for c in candidates],
    )


def write_account_evaluation(evaluation: AccountEvaluation, path: Path) -> Path:
    """Persist an account evaluation as JSON."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(evaluation), indent=2, default=str) + "\n")
    return path
