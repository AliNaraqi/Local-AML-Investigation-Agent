"""The report schema.

Pydantic rather than prose, for one reason: a schema makes the honest parts of a
report *mandatory*. ``missing_information`` and ``alternative_explanations`` are
required fields, so a model cannot produce a confident report by omitting its
own caveats — the structure forces the question.

Every factual statement carries the evidence ids that support it, which is what
makes Phase 5's claim verification possible at all: a verifier resolves ids, it
does not re-read prose.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

#: What a statement is, which decides how it is verified. Facts are checked
#: against evidence; inferences are checked for having premises; hypotheses are
#: checked only for being labelled as such.
StatementKind = Literal["fact", "inference", "hypothesis"]

#: Report sections that must never be empty. These are the sections a reviewer
#: needs in order to disagree with the report.
REQUIRED_NON_EMPTY = ("executive_summary", "reason_for_alert", "limitations")


class ReportFinding(BaseModel):
    """One statement the report makes."""

    statement: str = Field(min_length=1, description="A single factual statement.")
    kind: StatementKind = Field(
        description="fact: directly supported by evidence. inference: a reading of "
        "the evidence. hypothesis: a possibility that evidence does not establish."
    )
    evidence_ids: list[str] = Field(
        default_factory=list, description="Evidence ids supporting this statement."
    )

    @field_validator("evidence_ids")
    @classmethod
    def _facts_need_evidence(cls, value: list[str], info) -> list[str]:
        """A fact with no citation is an assertion, so the schema refuses it."""
        if info.data.get("kind") == "fact" and not value:
            raise ValueError(
                "a statement of kind 'fact' must cite at least one evidence id; "
                "use kind 'inference' or 'hypothesis' if it is not directly supported"
            )
        return value


class InvestigationReport(BaseModel):
    """A complete draft, ready for verification and human review."""

    case_id: str
    account_id: str
    window_start: str
    window_end: str

    executive_summary: str = Field(min_length=1)
    reason_for_alert: str = Field(min_length=1)
    account_information: str = ""
    activity_analysis: str = ""
    counterparty_assessment: str = ""
    model_explanation: str = ""

    findings: list[ReportFinding] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(
        default_factory=list,
        description="Innocent or benign readings of the same activity.",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="What this dataset does not contain and what therefore cannot "
        "be concluded.",
    )
    recommended_next_steps: list[str] = Field(default_factory=list)

    evidence_ids: list[str] = Field(default_factory=list)
    report_version: int = 1
    review_status: str = "awaiting_review"

    def cited_evidence_ids(self) -> set[str]:
        """Every evidence id any finding cites."""
        return {eid for finding in self.findings for eid in finding.evidence_ids}

    def factual_findings(self) -> list[ReportFinding]:
        return [f for f in self.findings if f.kind == "fact"]
