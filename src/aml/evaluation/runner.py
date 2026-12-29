"""Running an evaluation set through the agent and collecting measurements.

Two things this does that a plain loop would not:

**It records operational cost, not just quality.** Plan 5.4 asks for latency,
tool calls and completion rate alongside the quality figures, because an agent
that produces excellent reports in forty minutes each is a different proposition
from one that does it in two.

**It never lets one case's failure end the run.** A case that crashes is
recorded as a failed case and the set continues. An evaluation harness that
aborts on the first bad case reports nothing about the other 29, and the failure
rate is itself a measurement the plan asks for.

Human review is *not* performed here. The graph halts at its interrupt, which
is the correct terminal state for an unreviewed case, and the metrics are
"before human review". Plan 5.3 asks for both before and after; after requires a
human, so it is a separate pass over the same checkpoints.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import polars as pl

from aml.evaluation.escr import AgentMetrics, aggregate_cases
from aml.evaluation.targets import TargetReport, check_targets


@dataclass(frozen=True)
class CaseOutcome:
    """What running one case produced."""

    case_id: str
    account_id: str
    stratum: str
    status: str
    ok: bool
    seconds: float
    tool_calls: int
    failed_tool_calls: int
    evidence_count: int
    claim_count: int
    verification: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    failure: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationResult:
    """Everything one evaluation run measured."""

    outcomes: list[CaseOutcome] = field(default_factory=list)
    agent_metrics: AgentMetrics = field(default_factory=AgentMetrics)
    targets: TargetReport = field(default_factory=TargetReport)
    case_set_summary: dict[str, Any] = field(default_factory=dict)
    ablation: str = "full"

    @property
    def completed(self) -> list[CaseOutcome]:
        return [o for o in self.outcomes if o.ok]

    @property
    def completion_rate(self) -> float | None:
        return len(self.completed) / len(self.outcomes) if self.outcomes else None

    def operational(self) -> dict[str, Any]:
        """Latency and cost figures (plan 5.4)."""
        durations = sorted(o.seconds for o in self.completed)
        total_calls = sum(o.tool_calls for o in self.outcomes)
        failed_calls = sum(o.failed_tool_calls for o in self.outcomes)
        return {
            "case_count": len(self.outcomes),
            "completed": len(self.completed),
            "completion_rate": self.completion_rate,
            "median_seconds": _percentile(durations, 0.5),
            "p95_seconds": _percentile(durations, 0.95),
            "total_seconds": sum(durations),
            "mean_tool_calls_per_case": (
                total_calls / len(self.outcomes) if self.outcomes else None
            ),
            "tool_call_success_rate": (
                100.0 * (total_calls - failed_calls) / total_calls if total_calls else None
            ),
        }

    def measurements(self) -> dict[str, float | None]:
        """The values the acceptance targets are checked against."""
        metrics = self.agent_metrics
        operational = self.operational()
        numeric_failures = sum(
            1
            for outcome in self.outcomes
            for claim in outcome.verification.get("claims", [])
            if claim.get("gate") == "numeric" and claim.get("status") == "contradicted"
        )
        numeric_total = sum(
            1
            for outcome in self.outcomes
            for claim in outcome.verification.get("claims", [])
            if claim.get("numeric_figures")
        )
        return {
            "escr": metrics.micro_escr,
            "reference_validity": (
                metrics.mean_reference_validity * 100.0
                if metrics.mean_reference_validity is not None
                else None
            ),
            "numerical_accuracy": (
                100.0 * (numeric_total - numeric_failures) / numeric_total
                if numeric_total
                else None
            ),
            # Before human review no case is approved, so this is 0 by
            # construction and reported as such rather than inflated.
            "contradicted_in_approved": float(
                sum(
                    1
                    for outcome in self.outcomes
                    if outcome.status == "approved"
                    for claim in outcome.verification.get("claims", [])
                    if claim.get("status") == "contradicted"
                )
            ),
            "tool_success_rate": operational["tool_call_success_rate"],
            "valid_report_rate": (
                100.0 * sum(1 for o in self.completed if o.verification is not None)
                / len(self.outcomes)
                if self.outcomes
                else None
            ),
            "approval_gate_enforcement": (
                100.0
                * sum(1 for o in self.outcomes if o.status != "approved")
                / len(self.outcomes)
                if self.outcomes
                else None
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "ablation": self.ablation,
            "case_set": self.case_set_summary,
            "operational": self.operational(),
            "agent_metrics": self.agent_metrics.to_dict(),
            "targets": self.targets.to_dict(),
            "outcomes": [o.to_dict() for o in self.outcomes],
            "note": (
                "Metrics are measured BEFORE human review: no case in this run "
                "was approved, so approval_gate_enforcement is 100% by "
                "construction and contradicted_in_approved is 0 by construction."
            ),
        }


def _percentile(ordered: list[float], fraction: float) -> float | None:
    if not ordered:
        return None
    index = min(int(fraction * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def run_evaluation(
    cases: pl.DataFrame,
    run_case,
    case_set_summary: dict[str, Any] | None = None,
    ablation: str = "full",
    bootstrap_samples: int = 2_000,
    seed: int = 0,
) -> EvaluationResult:
    """Run every case through ``run_case`` and aggregate the measurements.

    ``run_case`` takes one case row (a dict) and returns the final graph state.
    Injected rather than constructed here so the harness can be tested without a
    model and so an ablation can supply a different pipeline.
    """
    outcomes: list[CaseOutcome] = []
    records: list[dict[str, Any]] = []

    for row in cases.iter_rows(named=True):
        started = time.perf_counter()
        try:
            state = run_case(row)
            elapsed = time.perf_counter() - started
            tool_calls = state.get("tool_calls", [])
            verification = state.get("verification") or {}
            outcomes.append(
                CaseOutcome(
                    case_id=row["case_id"],
                    account_id=row["account_id"],
                    stratum=row.get("stratum", "unknown"),
                    status=state.get("review_status", "unknown"),
                    ok=True,
                    seconds=elapsed,
                    tool_calls=len(tool_calls),
                    failed_tool_calls=sum(1 for c in tool_calls if not c.get("ok")),
                    evidence_count=len(state.get("evidence_ids", [])),
                    claim_count=len(verification.get("claims", [])),
                    verification=verification,
                    errors=list(state.get("errors", [])),
                )
            )
            records.append({"case_id": row["case_id"], "verification": verification})
        except Exception as exc:
            # One bad case must not end the run: the other cases are still
            # measurable, and the failure rate is itself a measurement.
            outcomes.append(
                CaseOutcome(
                    case_id=row["case_id"],
                    account_id=row["account_id"],
                    stratum=row.get("stratum", "unknown"),
                    status="failed",
                    ok=False,
                    seconds=time.perf_counter() - started,
                    tool_calls=0,
                    failed_tool_calls=0,
                    evidence_count=0,
                    claim_count=0,
                    failure=f"{type(exc).__name__}: {exc}",
                )
            )

    result = EvaluationResult(
        outcomes=outcomes,
        agent_metrics=aggregate_cases(
            records, bootstrap_samples=bootstrap_samples, seed=seed
        ),
        case_set_summary=case_set_summary or {},
        ablation=ablation,
    )
    return EvaluationResult(
        outcomes=result.outcomes,
        agent_metrics=result.agent_metrics,
        targets=check_targets(result.measurements()),
        case_set_summary=result.case_set_summary,
        ablation=result.ablation,
    )
