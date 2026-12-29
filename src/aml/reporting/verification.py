"""Claim verification: references, then arithmetic, then judgement.

Three gates in a fixed order, cheapest and most certain first. Each can only
*fail* a claim, and a claim must clear all three to be supported:

1. **Citation integrity** (:mod:`aml.reporting.references`) — the cited ids
   exist, belong to this case, are not error records, and fall in the window.
2. **Arithmetic** (:mod:`aml.reporting.numeric`) — every figure the claim
   asserts appears in the evidence it cites.
3. **Qualitative judgement** — a model call, and only for what the first two
   cannot settle.

The order matters. A fabricated figure is caught deterministically and never
reaches a model that might rationalise it, and a claim whose citation is broken
is never judged against evidence it was not entitled to. The model is the last
resort rather than the first, which is the plan's requirement that the writer's
self-assessment must not be the sole evaluator.

ESCR is computed here because its denominator is a verification decision, not a
reporting one: only *fully supported* claims count toward the numerator, and
every verifiable claim counts toward the denominator whether or not it was cited.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from aml.reporting.claims import split_into_atomic_claims
from aml.reporting.numeric import check_numbers_against_evidence
from aml.reporting.references import ReferenceReport, check_evidence_references

#: The four statuses, from plan section 5.
SUPPORTED = "supported"
PARTIALLY_SUPPORTED = "partially_supported"
UNSUPPORTED = "unsupported"
CONTRADICTED = "contradicted"
STATUSES = (SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTED)

#: Statuses that leave a claim not fully established.
NOT_FULLY_SUPPORTED = (PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTED)


@dataclass(frozen=True)
class ClaimResult:
    """One atomic claim's verdict and how it was reached."""

    claim: str
    status: str
    evidence_ids: list[str]
    reason: str
    source_statement: str
    gate: str
    numeric_figures: list[float] = field(default_factory=list)
    unmatched_figures: list[float] = field(default_factory=list)

    @property
    def fully_supported(self) -> bool:
        return self.status == SUPPORTED


@dataclass(frozen=True)
class VerificationReport:
    """Everything verification determined about one draft."""

    claims: list[ClaimResult] = field(default_factory=list)
    references: ReferenceReport | None = None

    @property
    def verifiable_count(self) -> int:
        return len(self.claims)

    @property
    def supported_count(self) -> int:
        return sum(1 for c in self.claims if c.fully_supported)

    @property
    def escr(self) -> float | None:
        """Evidence-Supported Claim Rate, as a percentage.

        ``None`` — not 100 — when a report makes no verifiable claims. A report
        that asserts nothing has an undefined rate, and scoring it as perfect
        would reward saying nothing (plan section 5.2).
        """
        if not self.claims:
            return None
        return 100.0 * self.supported_count / len(self.claims)

    @property
    def unresolved_statements(self) -> list[str]:
        """Original statements with at least one claim that did not hold."""
        return sorted(
            {c.source_statement for c in self.claims if c.status in NOT_FULLY_SUPPORTED}
        )

    @property
    def contradicted_statements(self) -> list[str]:
        return sorted(
            {c.source_statement for c in self.claims if c.status == CONTRADICTED}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claims": [asdict(c) for c in self.claims],
            "escr": self.escr,
            "verifiable_count": self.verifiable_count,
            "supported_count": self.supported_count,
            "reference_validity_rate": (
                self.references.validity_rate if self.references else None
            ),
            "reference_problems": (
                [p.to_dict() for p in self.references.problems] if self.references else []
            ),
        }


def verify_report(
    findings: list[dict],
    ledger,
    case_id: str,
    window_start: datetime,
    window_end: datetime,
    judge=None,
) -> VerificationReport:
    """Verify every factual finding in a draft.

    ``judge`` is a callable taking ``(claim, evidence_results)`` and returning
    ``(status, reason)``. When omitted, claims that clear the deterministic
    gates are reported as ``partially_supported``: the figures check out but
    nobody has assessed whether the sentence says what the evidence shows, and
    calling that "supported" would overstate what was actually checked.
    """
    all_cited = [
        eid
        for finding in findings
        if finding.get("kind") == "fact"
        for eid in finding.get("evidence_ids", [])
    ]
    references = check_evidence_references(
        cited_ids=all_cited,
        ledger=ledger,
        case_id=case_id,
        window_start=window_start,
        window_end=window_end,
    )
    bad_ids = {problem.evidence_id for problem in references.problems}

    results: list[ClaimResult] = []
    for finding in findings:
        if finding.get("kind") != "fact":
            continue
        statement = finding.get("statement", "")
        cited = list(finding.get("evidence_ids", []))

        for claim in split_into_atomic_claims(statement):
            results.append(
                _verify_claim(claim, statement, cited, bad_ids, ledger, case_id, judge)
            )

    return VerificationReport(claims=results, references=references)


def _verify_claim(
    claim: str,
    statement: str,
    cited: list[str],
    bad_ids: set[str],
    ledger,
    case_id: str,
    judge,
) -> ClaimResult:
    """Run one claim through the three gates."""
    # --- gate 1: citation integrity ---
    offending = [eid for eid in cited if eid in bad_ids]
    if offending or not cited:
        return ClaimResult(
            claim=claim,
            status=UNSUPPORTED,
            evidence_ids=cited,
            reason=(
                f"cites unusable evidence ({', '.join(offending)})"
                if offending
                else "cites no evidence"
            ),
            source_statement=statement,
            gate="references",
        )

    usable = []
    for evidence_id in cited:
        try:
            usable.append(ledger.get(evidence_id, case_id=case_id))
        except (KeyError, PermissionError):
            continue
    evidence_results = [record.result for record in usable]

    # --- gate 2: arithmetic ---
    numeric = check_numbers_against_evidence(claim, evidence_results)
    if not numeric.passed:
        return ClaimResult(
            claim=claim,
            # A figure absent from the evidence that is supposed to contain it
            # is a conflict with that evidence, not merely a gap in it.
            status=CONTRADICTED,
            evidence_ids=cited,
            reason=numeric.reason,
            source_statement=statement,
            gate="numeric",
            numeric_figures=numeric.claimed,
            unmatched_figures=numeric.unmatched,
        )

    # --- gate 3: qualitative judgement ---
    if judge is None:
        return ClaimResult(
            claim=claim,
            status=PARTIALLY_SUPPORTED,
            evidence_ids=cited,
            reason=(
                "figures check out against the cited evidence, but no qualitative "
                "judgement was performed"
            ),
            source_statement=statement,
            gate="numeric",
            numeric_figures=numeric.claimed,
        )

    status, reason = judge(claim, evidence_results)
    if status not in STATUSES:
        status, reason = UNSUPPORTED, f"judge returned an unknown status {status!r}"
    return ClaimResult(
        claim=claim,
        status=status,
        evidence_ids=cited,
        reason=reason,
        source_statement=statement,
        gate="judge",
        numeric_figures=numeric.claimed,
    )
