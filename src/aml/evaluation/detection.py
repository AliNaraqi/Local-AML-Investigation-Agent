"""Comparing measured detection results with the published AMLworld figures.

Plan section 5.1. The published numbers are Table 2 of Altman et al. (2023) and
are reproduced here as *references*, not as targets and not as a leaderboard
this project competes on.

The comparison is deliberately hedged in code, not just in prose, because a
bare "0.6619 vs 0.6323" invites a claim nobody can support. Every comparison
carries the deviations from the original protocol that make it not like-for-like,
and :meth:`BenchmarkComparison.is_like_for_like` is false whenever any deviation
is recorded — which, for this project, is always.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Table 2 of the NeurIPS 2023 paper: minority-class F1, as percentages,
#: mean +/- standard deviation over the paper's runs.
PUBLISHED_F1: dict[str, dict[str, tuple[float, float]]] = {
    "HI-Small": {
        "GIN": (28.70, 1.13),
        "GIN + Edge Updates": (47.73, 7.86),
        "PNA": (56.77, 2.41),
        "GFP + LightGBM": (62.86, 0.25),
        "GFP + XGBoost": (63.23, 0.17),
    },
    "LI-Small": {
        "GIN": (7.90, 2.78),
        "GIN + Edge Updates": (20.62, 2.41),
        "PNA": (16.45, 1.46),
        "GFP + LightGBM": (20.83, 1.50),
        "GFP + XGBoost": (27.30, 0.33),
    },
}

#: Deviations from the paper's protocol that apply to every result this project
#: produces. Recorded once here so no comparison can omit them.
STANDING_DEVIATIONS: tuple[str, ...] = (
    "Features are point-in-time account history, not the paper's Graph Feature "
    "Preprocessor; no graph features are used at all.",
    "Split boundaries, hyperparameters, seeds and tie handling are this "
    "project's own, not the paper's.",
    "Results are from a single seed, so no standard deviation is available to "
    "compare against the paper's spread.",
    "Scoring is strictly point-in-time: a transaction's features never see "
    "another transaction from the same minute. The paper's GNN protocol uses "
    "cumulative snapshots that can include edges from the evaluated batch.",
)


@dataclass(frozen=True)
class BenchmarkComparison:
    """One measured result set against the published figures for a dataset."""

    dataset: str
    measured: dict[str, float] = field(default_factory=dict)
    deviations: list[str] = field(default_factory=list)

    @property
    def published(self) -> dict[str, tuple[float, float]]:
        return PUBLISHED_F1.get(self.dataset, {})

    @property
    def is_like_for_like(self) -> bool:
        """Whether the measured figures can be compared directly. Never true here."""
        return not self.deviations

    @property
    def best_published(self) -> tuple[str, float, float] | None:
        if not self.published:
            return None
        name, (mean, sd) = max(self.published.items(), key=lambda kv: kv[1][0])
        return name, mean, sd

    def rows(self) -> list[dict[str, Any]]:
        """One row per model, published and measured side by side."""
        rows = [
            {
                "model": name,
                "source": "published (Altman et al. 2023, Table 2)",
                "f1_percent": mean,
                "f1_sd": sd,
            }
            for name, (mean, sd) in sorted(
                self.published.items(), key=lambda kv: kv[1][0], reverse=True
            )
        ]
        rows += [
            {
                "model": name,
                "source": "measured (this project)",
                "f1_percent": value * 100.0 if value <= 1.0 else value,
                "f1_sd": None,
            }
            for name, value in sorted(
                self.measured.items(), key=lambda kv: kv[1], reverse=True
            )
        ]
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "rows": self.rows(),
            "best_published": self.best_published,
            "is_like_for_like": self.is_like_for_like,
            "deviations": self.deviations,
            "interpretation": self.interpretation(),
        }

    def interpretation(self) -> str:
        """One sentence a reader can quote without overstating the result."""
        if self.is_like_for_like:
            return "Protocols match; the figures are directly comparable."
        return (
            "These figures are NOT directly comparable with the published "
            "results: the protocol differs in "
            f"{len(self.deviations)} recorded way(s). Read the measured values "
            "as the performance of a different feature set under a related "
            "protocol, not as a benchmark result."
        )


def compare_to_published(
    dataset: str,
    measured_f1: dict[str, float],
    extra_deviations: tuple[str, ...] = (),
) -> BenchmarkComparison:
    """Build a hedged comparison for one dataset's measured F1 scores."""
    if dataset not in PUBLISHED_F1:
        raise ValueError(
            f"no published figures for {dataset!r}; "
            f"known datasets: {', '.join(sorted(PUBLISHED_F1))}"
        )
    return BenchmarkComparison(
        dataset=dataset,
        measured=dict(measured_f1),
        deviations=[*STANDING_DEVIATIONS, *extra_deviations],
    )
