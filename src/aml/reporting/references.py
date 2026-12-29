"""Citation integrity.

Plan section 5: *verify that each cited evidence ID exists, belongs to the case,
falls within the allowable investigation window and actually substantiates the
claim*. The last of those is claim verification; the first three are mechanical,
and they are checked here because a citation can be wrong in ways that reading
the prose will never reveal.

Four failures, each of which a naive "does this id resolve?" check would miss:

- **missing** — the id resolves to nothing. A fabricated citation.
- **wrong_case** — the id exists, but in another investigation. It would pass an
  existence check while pointing at data this case was never allowed to see.
- **error_record** — the id resolves to a *failed* retrieval. An error record
  proves a tool failed; it supports no statement about an account.
- **outside_window** — the evidence was retrieved as of a time outside the
  investigation window, so it describes a period the report is not about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

#: What can be wrong with a citation.
ProblemKind = str


@dataclass(frozen=True)
class ReferenceProblem:
    """One bad citation."""

    evidence_id: str
    kind: ProblemKind
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"evidence_id": self.evidence_id, "kind": self.kind, "detail": self.detail}


@dataclass(frozen=True)
class ReferenceReport:
    """The outcome of checking every citation in a report."""

    checked: int
    valid: int
    problems: list[ReferenceProblem] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return not self.problems

    @property
    def validity_rate(self) -> float | None:
        """Share of citations that are sound, or None when there are none.

        None rather than 1.0: a report citing nothing has not achieved perfect
        citation integrity, and averaging it in as 100% would reward silence.
        """
        return self.valid / self.checked if self.checked else None


def check_evidence_references(
    cited_ids: list[str],
    ledger,
    case_id: str,
    window_start: datetime,
    window_end: datetime,
) -> ReferenceReport:
    """Check every cited evidence id against the ledger and the case scope."""
    problems: list[ReferenceProblem] = []
    valid = 0

    for evidence_id in cited_ids:
        try:
            record = ledger.get(evidence_id)
        except KeyError:
            problems.append(
                ReferenceProblem(
                    evidence_id=evidence_id,
                    kind="missing",
                    detail=f"{evidence_id} does not exist in the evidence ledger",
                )
            )
            continue

        if record.case_id != case_id:
            problems.append(
                ReferenceProblem(
                    evidence_id=evidence_id,
                    kind="wrong_case",
                    detail=(
                        f"{evidence_id} belongs to case {record.case_id}, "
                        f"not {case_id}"
                    ),
                )
            )
            continue

        if record.is_error:
            problems.append(
                ReferenceProblem(
                    evidence_id=evidence_id,
                    kind="error_record",
                    detail=(
                        f"{evidence_id} records a failed retrieval "
                        f"({record.error}) and supports no statement"
                    ),
                )
            )
            continue

        if record.as_of:
            as_of = datetime.fromisoformat(record.as_of)
            if not window_start <= as_of <= window_end:
                problems.append(
                    ReferenceProblem(
                        evidence_id=evidence_id,
                        kind="outside_window",
                        detail=(
                            f"{evidence_id} was retrieved as of {record.as_of}, "
                            f"outside the investigation window "
                            f"{window_start.isoformat()} to {window_end.isoformat()}"
                        ),
                    )
                )
                continue

        valid += 1

    return ReferenceReport(checked=len(cited_ids), valid=valid, problems=problems)
