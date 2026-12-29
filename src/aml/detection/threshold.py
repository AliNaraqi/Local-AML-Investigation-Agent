"""Choose an operating threshold on validation data, then freeze it.

The published AMLworld comparison is a minority-class F1, which depends
entirely on where the threshold sits. Selecting it on the split being reported
would be tuning on test, so selection happens here against validation and the
result is passed to test evaluation unchanged.

Candidate thresholds are the distinct scores themselves rather than a fixed
grid: with a 0.1% positive rate the interesting region is a narrow band of high
scores that a uniform grid would step straight over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aml.detection.metrics import ThresholdMetrics, confusion_at_threshold

OBJECTIVES = ("f1", "recall_at_precision")

#: Upper bound on candidate thresholds evaluated. The sweep is O(candidates x n),
#: so the score distribution is subsampled by quantile beyond this.
_MAX_CANDIDATES = 2_000


@dataclass(frozen=True)
class ThresholdSweep:
    """The chosen threshold and the full curve it was chosen from."""

    threshold: float
    objective: str
    metrics: ThresholdMetrics
    candidates: list[ThresholdMetrics]
    unreachable: bool = False

    @property
    def best(self) -> ThresholdMetrics:
        return self.metrics


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Distinct scores, thinned by quantile if there are too many."""
    distinct = np.unique(scores)
    if len(distinct) > _MAX_CANDIDATES:
        quantiles = np.linspace(0.0, 1.0, _MAX_CANDIDATES)
        distinct = np.unique(np.quantile(distinct, quantiles))
    return distinct


def select_threshold(
    y: np.ndarray,
    scores: np.ndarray,
    objective: str = "f1",
    min_precision: float = 0.0,
    max_flagged: int | None = None,
) -> ThresholdSweep:
    """Sweep candidate thresholds and pick one by ``objective``.

    ``max_flagged`` expresses analyst capacity: thresholds that would flag more
    than that are excluded before the objective is applied, so the chosen point
    is one a team could actually work.
    """
    if objective not in OBJECTIVES:
        raise ValueError(
            f"unknown objective {objective!r}; expected one of {', '.join(OBJECTIVES)}"
        )
    if len(y) != len(scores):
        raise ValueError(f"length mismatch: {len(y)} labels, {len(scores)} scores")
    if int(np.sum(y == 1)) == 0:
        raise ValueError("cannot select a threshold on a split with no positives")

    candidates: list[ThresholdMetrics] = []
    for threshold in _candidate_thresholds(scores):
        c = confusion_at_threshold(y, scores, float(threshold))
        candidates.append(
            ThresholdMetrics.from_confusion(c.tp, c.fp, c.fn, c.tn, float(threshold))
        )

    affordable = [c for c in candidates if max_flagged is None or c.flagged <= max_flagged]
    if not affordable:
        # Even the strictest threshold exceeds the budget; take the strictest.
        affordable = [max(candidates, key=lambda c: c.threshold)]

    unreachable = False
    if objective == "f1":
        best = max(affordable, key=lambda c: (c.f1, c.precision, -c.threshold))
    else:
        qualifying = [c for c in affordable if c.precision >= min_precision]
        if qualifying:
            best = max(qualifying, key=lambda c: (c.recall, c.precision, -c.threshold))
        else:
            # Report the closest achievable point and say so, rather than
            # pretending a precision target was met.
            unreachable = True
            best = max(affordable, key=lambda c: (c.precision, c.recall, -c.threshold))

    return ThresholdSweep(
        threshold=best.threshold,
        objective=objective,
        metrics=best,
        candidates=candidates,
        unreachable=unreachable,
    )
