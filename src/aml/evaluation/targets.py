"""Checking measurements against the plan's engineering acceptance targets.

Plan section 5.4 lists these explicitly as *design goals, not AMLworld-published
results*, and that distinction is carried into the output: a target is something
this project set for itself, and missing one is a finding about the system, not
a contradiction of any published benchmark.

A target with no measurement is reported as ``not_measured`` rather than passed
or failed. Treating an absent measurement as a pass is how an acceptance table
comes to assert things nobody checked.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Outcome = Literal["pass", "fail", "not_measured"]


@dataclass(frozen=True)
class Target:
    """One acceptance target."""

    key: str
    description: str
    threshold: float
    comparison: Literal[">=", "<=", "=="]
    unit: str = ""

    def evaluate(self, value: float | None) -> Outcome:
        if value is None:
            return "not_measured"
        if self.comparison == ">=":
            return "pass" if value >= self.threshold else "fail"
        if self.comparison == "<=":
            return "pass" if value <= self.threshold else "fail"
        return "pass" if value == self.threshold else "fail"


#: Plan section 5.4, verbatim in substance.
TARGETS: tuple[Target, ...] = (
    Target(
        "escr",
        "Fully evidence-supported claims",
        95.0,
        ">=",
        "%",
    ),
    Target(
        "reference_validity",
        "Valid evidence references",
        100.0,
        ">=",
        "%",
    ),
    Target(
        "numerical_accuracy",
        "Numerical accuracy",
        100.0,
        ">=",
        "%",
    ),
    Target(
        "contradicted_in_approved",
        "Contradicted material claims in approved reports",
        0.0,
        "<=",
        "claims",
    ),
    Target(
        "tool_success_rate",
        "Successful MCP tool executions",
        98.0,
        ">=",
        "%",
    ),
    Target(
        "valid_report_rate",
        "Valid structured reports",
        99.0,
        ">=",
        "%",
    ),
    Target(
        "approval_gate_enforcement",
        "Approval gate enforcement",
        100.0,
        ">=",
        "%",
    ),
)

TARGET_KEYS = tuple(target.key for target in TARGETS)


@dataclass(frozen=True)
class TargetResult:
    """One target, its measurement and the verdict."""

    key: str
    description: str
    threshold: float
    comparison: str
    unit: str
    measured: float | None
    outcome: Outcome

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TargetReport:
    """All targets against one run's measurements."""

    results: list[TargetResult] = field(default_factory=list)

    @property
    def passed(self) -> list[TargetResult]:
        return [r for r in self.results if r.outcome == "pass"]

    @property
    def failed(self) -> list[TargetResult]:
        return [r for r in self.results if r.outcome == "fail"]

    @property
    def not_measured(self) -> list[TargetResult]:
        return [r for r in self.results if r.outcome == "not_measured"]

    @property
    def all_measured_passed(self) -> bool:
        """True only if nothing failed. Says nothing about what was not measured."""
        return not self.failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [r.to_dict() for r in self.results],
            "passed": len(self.passed),
            "failed": len(self.failed),
            "not_measured": len(self.not_measured),
            "note": (
                "These are engineering design goals set by this project, not "
                "AMLworld-published results. A target with no measurement is "
                "reported as not_measured, never as a pass."
            ),
        }


def check_targets(measurements: dict[str, float | None]) -> TargetReport:
    """Evaluate every target against the measurements supplied."""
    return TargetReport(
        results=[
            TargetResult(
                key=target.key,
                description=target.description,
                threshold=target.threshold,
                comparison=target.comparison,
                unit=target.unit,
                measured=measurements.get(target.key),
                outcome=target.evaluate(measurements.get(target.key)),
            )
            for target in TARGETS
        ]
    )
