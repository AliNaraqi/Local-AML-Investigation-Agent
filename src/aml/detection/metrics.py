"""Detection metrics for a heavily imbalanced binary problem.

HI-Small's positive rate is about 0.1%, so accuracy is meaningless and every
figure here is positive-class oriented. The confusion matrix is computed
directly rather than via a library helper, because the published AMLworld
comparison is a minority-class F1 and the exact tie and boundary conventions
need to be visible in the code.

Convention: a score **greater than or equal to** the threshold is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

#: Alert-queue depths reported by default, chosen to span a plausible analyst
#: workload for a ~1M-row evaluation split.
DEFAULT_K_VALUES = (100, 500, 1_000, 5_000)


@dataclass(frozen=True)
class Confusion:
    """Counts at one threshold."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def flagged(self) -> int:
        return self.tp + self.fp


@dataclass(frozen=True)
class ThresholdMetrics:
    """Point metrics at one threshold."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    flagged: int

    @classmethod
    def from_confusion(
        cls, tp: int, fp: int, fn: int, tn: int, threshold: float
    ) -> ThresholdMetrics:
        """Derive point metrics, treating empty denominators as 0 rather than NaN.

        A threshold that flags nothing has no defined precision; reporting 0
        keeps a sweep comparable and never silently propagates NaN into a
        selected threshold.
        """
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return cls(
            threshold=float(threshold),
            tp=int(tp),
            fp=int(fp),
            fn=int(fn),
            tn=int(tn),
            precision=precision,
            recall=recall,
            f1=f1,
            false_positive_rate=fpr,
            flagged=int(tp + fp),
        )


@dataclass(frozen=True)
class ScoreEvaluation:
    """Everything measured for one set of scores against one label vector."""

    n_rows: int
    positive_count: int
    positive_rate: float
    roc_auc: float
    average_precision: float
    at_threshold: ThresholdMetrics
    precision_at_k: dict[int, float] = field(default_factory=dict)


def _validate(y: np.ndarray, scores: np.ndarray) -> None:
    if len(y) != len(scores):
        raise ValueError(f"length mismatch: {len(y)} labels, {len(scores)} scores")
    if len(y) == 0:
        raise ValueError("cannot evaluate an empty split")


def confusion_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> Confusion:
    """Count outcomes at one threshold (score >= threshold is flagged)."""
    _validate(y, scores)
    flagged = scores >= threshold
    positive = y == 1
    return Confusion(
        tp=int(np.sum(flagged & positive)),
        fp=int(np.sum(flagged & ~positive)),
        fn=int(np.sum(~flagged & positive)),
        tn=int(np.sum(~flagged & ~positive)),
    )


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Share of true positives among the ``k`` highest-scoring rows.

    This is the metric an analyst actually feels: it answers "if I work the top
    k alerts, how many are real?" independently of any threshold.
    """
    _validate(y, scores)
    k = min(int(k), len(scores))
    if k <= 0:
        return 0.0
    top = np.argpartition(-scores, k - 1)[:k]
    return float(np.sum(y[top] == 1) / k)


def evaluate_scores(
    y: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> ScoreEvaluation:
    """Evaluate scores at a fixed threshold plus threshold-free ranking metrics."""
    _validate(y, scores)
    positive_count = int(np.sum(y == 1))
    if positive_count == 0 or positive_count == len(y):
        raise ValueError(
            "evaluation needs both classes present; "
            f"got {positive_count} positives in {len(y)} rows"
        )

    confusion = confusion_at_threshold(y, scores, threshold)
    return ScoreEvaluation(
        n_rows=len(y),
        positive_count=positive_count,
        positive_rate=positive_count / len(y),
        roc_auc=float(roc_auc_score(y, scores)),
        average_precision=float(average_precision_score(y, scores)),
        at_threshold=ThresholdMetrics.from_confusion(
            confusion.tp, confusion.fp, confusion.fn, confusion.tn, threshold
        ),
        precision_at_k={k: precision_at_k(y, scores, k) for k in k_values},
    )
