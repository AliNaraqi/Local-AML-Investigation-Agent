"""Aggregating agent metrics across an evaluation set.

ESCR is reported two ways because they answer different questions and a single
figure hides which one you are reading (plan 5.2):

- **Micro** pools every claim across every case. One verbose case dominates.
- **Macro** averages per-case rates. A case making one claim counts as much as
  a case making nineteen.

Neither is reported alone, and cases with no verifiable claims are *excluded*
from macro rather than averaged in as 100% — the rate is undefined, not perfect,
and treating it as perfect rewards saying nothing.

ESCR alone is gameable in exactly two directions, so the metrics that detect
both travel beside it: claim counts per case (an agent raising its rate by
asserting less) and absolute counts of unsupported and contradicted claims (an
agent with a good rate still making material errors).

Confidence intervals resample **cases**, not claims. Claims within a case share
evidence, a model call and a prompt, so they are not independent draws; a
claim-level bootstrap would report an interval several times too narrow.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

#: Below this, a bootstrap interval is not meaningful and none is claimed.
MIN_CASES_FOR_INTERVAL = 5

#: Default resamples. Enough for a stable percentile interval at this scale.
DEFAULT_BOOTSTRAP = 2_000


@dataclass(frozen=True)
class AgentMetrics:
    """Everything measured across an evaluation set."""

    case_count: int = 0
    evaluable_case_count: int = 0
    empty_case_count: int = 0
    micro_escr: float | None = None
    macro_escr: float | None = None
    micro_escr_ci: tuple[float | None, float | None] = (None, None)
    total_claims: int = 0
    supported_claim_count: int = 0
    partially_supported_claim_count: int = 0
    unsupported_claim_count: int = 0
    contradicted_claim_count: int = 0
    mean_claims_per_case: float | None = None
    min_claims_per_case: int | None = None
    mean_reference_validity: float | None = None
    cases_with_citation_problems: int = 0
    per_case: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bootstrap_micro_ci(
    per_case: list[tuple[int, int]], samples: int, seed: int, confidence: float = 0.95
) -> tuple[float | None, float | None]:
    """Percentile interval for micro ESCR, resampling cases with replacement."""
    if len(per_case) < MIN_CASES_FOR_INTERVAL:
        return (None, None)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        draw = [per_case[rng.randrange(len(per_case))] for _ in range(len(per_case))]
        supported = sum(s for s, _ in draw)
        total = sum(t for _, t in draw)
        if total:
            estimates.append(100.0 * supported / total)
    if not estimates:
        return (None, None)
    estimates.sort()
    tail = (1.0 - confidence) / 2
    low = estimates[int(tail * (len(estimates) - 1))]
    high = estimates[int((1 - tail) * (len(estimates) - 1))]
    return (low, high)


def aggregate_cases(
    case_records: list[dict[str, Any]],
    bootstrap_samples: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
) -> AgentMetrics:
    """Aggregate per-case verification records into one set of metrics."""
    if not case_records:
        return AgentMetrics()

    status_counts = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
        "contradicted": 0,
    }
    per_case_rows: list[dict[str, Any]] = []
    per_case_counts: list[tuple[int, int]] = []
    per_case_rates: list[float] = []
    validities: list[float] = []
    citation_problem_cases = 0
    total_claims = 0

    for record in case_records:
        verification = record.get("verification") or {}
        claims = verification.get("claims", [])
        supported = sum(1 for c in claims if c.get("status") == "supported")
        for claim in claims:
            status = claim.get("status")
            if status in status_counts:
                status_counts[status] += 1
        total_claims += len(claims)

        if claims:
            per_case_counts.append((supported, len(claims)))
            per_case_rates.append(100.0 * supported / len(claims))

        validity = verification.get("reference_validity_rate")
        if validity is not None:
            validities.append(float(validity))
        if verification.get("reference_problems"):
            citation_problem_cases += 1

        per_case_rows.append(
            {
                "case_id": record.get("case_id"),
                "claims": len(claims),
                "supported": supported,
                "escr": (100.0 * supported / len(claims)) if claims else None,
                "reference_validity_rate": validity,
            }
        )

    evaluable = len(per_case_counts)
    pooled_supported = sum(s for s, _ in per_case_counts)
    pooled_total = sum(t for _, t in per_case_counts)

    return AgentMetrics(
        case_count=len(case_records),
        evaluable_case_count=evaluable,
        empty_case_count=len(case_records) - evaluable,
        micro_escr=(100.0 * pooled_supported / pooled_total) if pooled_total else None,
        macro_escr=statistics.fmean(per_case_rates) if per_case_rates else None,
        micro_escr_ci=_bootstrap_micro_ci(per_case_counts, bootstrap_samples, seed),
        total_claims=total_claims,
        supported_claim_count=status_counts["supported"],
        partially_supported_claim_count=status_counts["partially_supported"],
        unsupported_claim_count=status_counts["unsupported"],
        contradicted_claim_count=status_counts["contradicted"],
        mean_claims_per_case=(
            statistics.fmean([t for _, t in per_case_counts]) if per_case_counts else None
        ),
        min_claims_per_case=(
            min(t for _, t in per_case_counts) if per_case_counts else None
        ),
        mean_reference_validity=statistics.fmean(validities) if validities else None,
        cases_with_citation_problems=citation_problem_cases,
        per_case=per_case_rows,
    )
