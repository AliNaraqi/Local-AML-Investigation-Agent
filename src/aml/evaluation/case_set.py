"""Building a reproducible, stratified evaluation case set.

AMLworld ships no gold-standard investigation reports, so Phase 6 has to
construct its own evaluation population. Two plan requirements shape this:

**Detection failures are not silently excluded** (plan 5.3). An account-window
that is genuinely laundering but was never alerted cannot be *investigated* —
there is no alert to start from — so it cannot enter the investigation case set.
Dropping it would make the end-to-end figures describe only the cases detection
happened to catch. It therefore goes into a separately labelled diagnostic set,
counted and reported, so a reader can see what the investigation metrics do not
cover.

**Stratified sampling is recorded as such** (plan 5.3). Sampling true and false
positives in deliberate proportion is the only way to get enough of each to
measure anything, but it means unweighted metrics describe the *sample*, not the
deployment population. The strategy, the population counts, the realised
proportions and the true prevalence all travel with the set so no later table
can quietly present one as the other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

#: Every account-window falls into exactly one of these.
STRATA = ("true_positive", "false_positive", "missed_positive", "true_negative")

#: Strata an investigation can actually start from: an alert exists.
INVESTIGABLE_STRATA = ("true_positive", "false_positive")

#: Strata that are detection failures — recorded, never investigated.
DIAGNOSTIC_STRATA = ("missed_positive",)

_KEYS = ("account_id", "window_index")


@dataclass(frozen=True)
class CaseSet:
    """A sampled evaluation set plus everything needed to read it honestly."""

    cases: pl.DataFrame
    diagnostic: pl.DataFrame
    strategy: dict[str, Any]
    population: dict[str, int]
    sampled_proportions: dict[str, float] = field(default_factory=dict)

    @property
    def population_prevalence(self) -> float:
        """Share of all account-windows that are genuinely laundering."""
        total = sum(self.population.values())
        positives = self.population.get("true_positive", 0) + self.population.get(
            "missed_positive", 0
        )
        return positives / total if total else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "population": self.population,
            "population_prevalence": self.population_prevalence,
            "sampled_proportions": self.sampled_proportions,
            "case_count": self.cases.height,
            "diagnostic_count": self.diagnostic.height,
        }


def stratify_account_windows(alerts: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Label every account-window with its detection outcome."""
    alerted = alerts.select(*_KEYS).unique().with_columns(alerted=pl.lit(True))
    joined = labels.join(alerted, on=list(_KEYS), how="left").with_columns(
        alerted=pl.col("alerted").fill_null(False)  # noqa: FBT003 - a data value
    )
    positive = pl.col("is_laundering_account") == 1
    return (
        joined.with_columns(
            stratum=pl.when(positive & pl.col("alerted"))
            .then(pl.lit("true_positive"))
            .when(~positive & pl.col("alerted"))
            .then(pl.lit("false_positive"))
            .when(positive & ~pl.col("alerted"))
            .then(pl.lit("missed_positive"))
            .otherwise(pl.lit("true_negative"))
        )
        .join(alerts, on=list(_KEYS), how="left")
        .sort(*_KEYS)
    )


def build_case_set(
    alerts: pl.DataFrame,
    labels: pl.DataFrame,
    size: int,
    seed: int = 0,
    true_positive_share: float = 0.5,
) -> CaseSet:
    """Sample ``size`` investigable cases, balanced across the alerted strata.

    ``true_positive_share`` is deliberate over-sampling: at HI-Small's alert
    precision a natural sample would be mostly false positives, and the point of
    the set is to exercise both. The realised proportions are recorded.
    """
    stratified = stratify_account_windows(alerts, labels)
    population = {
        stratum: int(stratified.filter(pl.col("stratum") == stratum).height)
        for stratum in STRATA
    }
    if population["true_positive"] + population["missed_positive"] == 0:
        raise ValueError(
            "the population contains no positive account-windows; "
            "nothing about detection or investigation quality can be measured"
        )

    wanted = {
        "true_positive": round(size * true_positive_share),
        "false_positive": size - round(size * true_positive_share),
    }
    sampled = []
    for stratum, count in wanted.items():
        available = stratified.filter(pl.col("stratum") == stratum)
        if available.height == 0 or count <= 0:
            continue
        take = min(count, available.height)
        sampled.append(available.sample(n=take, seed=seed, shuffle=True))

    cases = (
        pl.concat(sampled).sort("alert_score", descending=True)
        if sampled
        else stratified.head(0)
    )
    cases = cases.with_row_index("_rank").with_columns(
        case_id=pl.format("EVAL-{}", pl.col("_rank").cast(pl.String).str.pad_start(4, "0"))
    ).drop("_rank")

    realised = {
        stratum: int(cases.filter(pl.col("stratum") == stratum).height)
        for stratum in INVESTIGABLE_STRATA
    }
    proportions = (
        {k: v / cases.height for k, v in realised.items()} if cases.height else {}
    )

    diagnostic = stratified.filter(pl.col("stratum").is_in(list(DIAGNOSTIC_STRATA)))

    return CaseSet(
        cases=cases,
        diagnostic=diagnostic,
        strategy={
            "seed": seed,
            "requested_size": size,
            "actual_size": int(cases.height),
            "stratified": True,
            "true_positive_share_requested": true_positive_share,
            "note": (
                "Alerted strata are deliberately over-sampled for true positives. "
                "Unweighted metrics on this set describe the sample, not the "
                "deployment population; see population_prevalence."
            ),
        },
        population=population,
        sampled_proportions=proportions,
    )


def take_balanced_subset(cases: pl.DataFrame, limit: int) -> pl.DataFrame:
    """Take ``limit`` cases while keeping the strata balanced.

    A case set is sorted by alert score, and alert score correlates with being a
    true positive — so taking the head of a balanced 10/10 set gave three true
    positives and an evaluation run that measured one stratum. The balance is
    the whole reason the set was stratified; a limit must not undo it.

    Within each stratum the highest-scoring cases are still taken: those are the
    ones an analyst would work first.
    """
    if limit <= 0 or limit >= cases.height:
        return cases

    strata = [s for s in INVESTIGABLE_STRATA if cases.filter(pl.col("stratum") == s).height]
    if not strata:
        return cases.head(limit)

    per_stratum, remainder = divmod(limit, len(strata))
    chunks = []
    for index, stratum in enumerate(strata):
        wanted = per_stratum + (1 if index < remainder else 0)
        if wanted:
            chunks.append(
                cases.filter(pl.col("stratum") == stratum)
                .sort("alert_score", descending=True)
                .head(wanted)
            )
    if not chunks:
        return cases.head(limit)
    return pl.concat(chunks).sort("alert_score", descending=True)
