"""The report schema's guarantees."""

import pytest
from pydantic import ValidationError

from aml.reporting.schema import InvestigationReport, ReportFinding


def _report(**overrides) -> dict:
    return {
        "case_id": "CASE-001",
        "account_id": "1244:800A79350",
        "window_start": "2022-09-08T00:00:00",
        "window_end": "2022-09-15T00:00:00",
        "executive_summary": "The account was alerted for review.",
        "reason_for_alert": "A transaction scored above the alerting threshold.",
        "limitations": ["No KYC data is available in this dataset."],
        **overrides,
    }


def test_a_fact_must_cite_evidence():
    """An uncited fact is an assertion, and the schema refuses it."""
    with pytest.raises(ValidationError, match="must cite at least one evidence id"):
        ReportFinding(statement="The account sent USD 32,000.", kind="fact", evidence_ids=[])


def test_an_inference_may_stand_without_a_citation():
    finding = ReportFinding(
        statement="The pattern is consistent with layering.", kind="inference"
    )
    assert finding.evidence_ids == []


def test_a_hypothesis_may_stand_without_a_citation():
    finding = ReportFinding(statement="The account may be a conduit.", kind="hypothesis")
    assert finding.kind == "hypothesis"


def test_a_report_requires_a_summary_and_a_reason():
    with pytest.raises(ValidationError):
        InvestigationReport(**_report(executive_summary=""))
    with pytest.raises(ValidationError):
        InvestigationReport(**_report(reason_for_alert=""))


def test_the_honesty_sections_are_part_of_the_schema():
    """A model cannot produce a confident report by omitting its caveats."""
    report = InvestigationReport(**_report())
    assert report.limitations
    assert report.alternative_explanations == []
    assert "alternative_explanations" in InvestigationReport.model_fields
    assert "limitations" in InvestigationReport.model_fields


def test_cited_evidence_ids_are_collected_across_findings():
    report = InvestigationReport(
        **_report(
            findings=[
                {"statement": "A", "kind": "fact", "evidence_ids": ["E-1", "E-2"]},
                {"statement": "B", "kind": "fact", "evidence_ids": ["E-2", "E-3"]},
            ]
        )
    )
    assert report.cited_evidence_ids() == {"E-1", "E-2", "E-3"}


def test_factual_findings_are_separable_from_opinion():
    report = InvestigationReport(
        **_report(
            findings=[
                {"statement": "A", "kind": "fact", "evidence_ids": ["E-1"]},
                {"statement": "B", "kind": "hypothesis"},
            ]
        )
    )
    assert [f.statement for f in report.factual_findings()] == ["A"]


def test_a_report_starts_awaiting_review_not_approved():
    """The model may not produce an approved report."""
    assert InvestigationReport(**_report()).review_status == "awaiting_review"
