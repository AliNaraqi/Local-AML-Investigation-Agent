"""Rendering a report."""

from aml.reporting.render import render_markdown

REPORT = {
    "case_id": "CASE-0000",
    "account_id": "1244:800A79350",
    "window_start": "2022-09-08T00:00:00",
    "window_end": "2022-09-15T00:00:00",
    "report_version": 1,
    "review_status": "awaiting_review",
    "executive_summary": "The account was alerted for review.",
    "reason_for_alert": "A transaction scored above the threshold.",
    "findings": [
        {"statement": "There were 23 transactions.", "kind": "fact", "evidence_ids": ["E-002"]},
        {"statement": "This may indicate layering.", "kind": "hypothesis", "evidence_ids": []},
    ],
    "alternative_explanations": ["Routine supplier payments."],
    "limitations": ["No KYC data exists in this dataset."],
    "recommended_next_steps": ["Review KYC."],
    "evidence_ids": ["E-001", "E-002"],
}

VERIFICATION = {
    "escr": 100.0,
    "verifiable_count": 1,
    "supported_count": 1,
    "reference_validity_rate": 1.0,
    "reference_problems": [],
    "claims": [{"claim": "There were 23 transactions.", "status": "supported", "reason": "ok"}],
}


def test_the_status_appears_before_any_finding():
    """A draft mistaken for an approved finding is the worst misreading."""
    output = render_markdown(REPORT)
    assert output.index("Pending analyst review") < output.index("There were 23 transactions")


def test_a_draft_says_plainly_that_it_is_not_approved():
    output = render_markdown(REPORT)
    assert "draft awaiting human review" in output
    assert "has not been approved" in output


def test_an_approved_report_says_a_human_approved_it():
    output = render_markdown({**REPORT, "review_status": "approved"})
    assert "approved** by a human analyst" in output


def test_the_standing_caveat_is_always_present():
    assert "not evidence of criminal intent" in render_markdown(REPORT)


def test_findings_keep_their_kind_and_their_citations():
    output = render_markdown(REPORT)
    assert "| Fact | There were 23 transactions. | `E-002` |" in output
    assert "Hypothesis — not established" in output


def test_a_hypothesis_is_visibly_distinguished_from_a_fact():
    output = render_markdown(REPORT)
    fact_row = [ln for ln in output.splitlines() if "23 transactions." in ln and "|" in ln][0]
    hypothesis_row = [ln for ln in output.splitlines() if "layering" in ln][0]
    assert "Fact" in fact_row
    assert "not established" in hypothesis_row


def test_empty_honesty_sections_say_so_rather_than_vanishing():
    """An absent section reads as "not applicable", which is a different claim."""
    output = render_markdown({**REPORT, "alternative_explanations": []})
    assert "Alternative explanations" in output
    assert "No alternative explanations were identified" in output


def test_every_numbered_section_of_the_template_is_present():
    output = render_markdown(REPORT, VERIFICATION)
    for heading in (
        "## 1. Executive summary",
        "## 2. Reason for the alert",
        "## 7. Findings",
        "## 8. Alternative explanations",
        "## 9. Missing information and limitations",
        "## 10. Recommended next investigative steps",
        "## 11. Evidence references",
        "## 12. Verification",
        "## 13. Human approval",
    ):
        assert heading in output


def test_verification_figures_are_rendered():
    output = render_markdown(REPORT, VERIFICATION)
    assert "Evidence-supported claim rate: 100.0%" in output
    assert "Valid evidence references: 100.0%" in output


def test_an_undefined_escr_is_labelled_not_shown_as_zero():
    output = render_markdown(
        REPORT, {**VERIFICATION, "escr": None, "verifiable_count": 0, "claims": []}
    )
    assert "undefined (no verifiable claims)" in output


def test_unsupported_claims_are_listed_for_the_reviewer():
    output = render_markdown(
        REPORT,
        {
            **VERIFICATION,
            "supported_count": 0,
            "escr": 0.0,
            "claims": [
                {
                    "claim": "The account sent USD 777.",
                    "status": "contradicted",
                    "reason": "no such figure in the cited evidence",
                }
            ],
        },
    )
    assert "Claims not fully supported" in output
    assert "contradicted" in output
    assert "no such figure" in output


def test_citation_problems_are_surfaced():
    output = render_markdown(
        REPORT,
        {
            **VERIFICATION,
            "reference_problems": [
                {"evidence_id": "E-999", "kind": "missing", "detail": "does not exist"}
            ],
        },
    )
    assert "Citation problems" in output
    assert "E-999" in output


def test_a_pipe_in_a_statement_does_not_break_the_table():
    output = render_markdown(
        {
            **REPORT,
            "findings": [
                {"statement": "A | B happened.", "kind": "fact", "evidence_ids": ["E-1"]}
            ],
        }
    )
    row = [ln for ln in output.splitlines() if "happened" in ln][0]
    assert "\\|" in row  # the statement's pipe is escaped
    # Four unescaped pipes: the row's three cell separators plus the closing one.
    assert row.replace("\\|", "").count("|") == 4


def test_missing_verification_is_stated_not_implied():
    output = render_markdown(REPORT)
    assert "No verification record is available" in output
