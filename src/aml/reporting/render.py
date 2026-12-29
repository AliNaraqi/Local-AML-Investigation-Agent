"""Rendering a stored report as Markdown.

The report is stored as structured JSON and rendered on the way out, never
written as prose and parsed back. Two consequences worth stating:

- **Every claim keeps its citation and its kind in the output.** A reader sees
  `[fact]` and `[hypothesis]` as distinct, and sees which evidence id each rests
  on. A rendering that smoothed those into flowing paragraphs would discard the
  one property that makes the report checkable.
- **The honest sections are never omitted when empty.** If a report has no
  alternative explanations, the section says so rather than disappearing — an
  absent section reads as "not applicable", which is a different claim from
  "none were identified".

Approval status appears at the top, because a draft that is mistaken for an
approved finding is the most consequential way this output can be misread.
"""

from __future__ import annotations

from typing import Any

#: How a finding's kind is labelled to a reader.
_KIND_LABEL = {
    "fact": "Fact",
    "inference": "Inference",
    "hypothesis": "Hypothesis — not established",
}

#: Shown under the title. Restated on every report rather than assumed known.
_STANDING_CAVEAT = (
    "A model alert is a prioritisation signal, not evidence of criminal intent "
    "or proof of money laundering. This report is generated from synthetic "
    "transaction data for research purposes."
)

_STATUS_LABEL = {
    "awaiting_review": "Pending analyst review",
    "approved": "Approved by analyst",
    "rejected": "Rejected by analyst",
    "revision_requested": "Revision requested by analyst",
}


def _bullets(items: list[str], empty: str) -> list[str]:
    if not items:
        return [f"_{empty}_"]
    return [f"- {item}" for item in items]


def render_markdown(
    report: dict[str, Any], verification: dict[str, Any] | None = None
) -> str:
    """Render a stored report dict as Markdown."""
    status = report.get("review_status", "awaiting_review")
    lines: list[str] = [
        f"# Investigation report — {report.get('case_id', 'unknown case')}",
        "",
        f"**Status:** {_STATUS_LABEL.get(status, status)}  ",
        f"**Account:** `{report.get('account_id', 'unknown')}`  ",
        f"**Window:** {report.get('window_start', '?')} to {report.get('window_end', '?')}  ",
        f"**Report version:** {report.get('report_version', 1)}",
        "",
        f"> {_STANDING_CAVEAT}",
        "",
        "## 1. Executive summary",
        "",
        report.get("executive_summary", "_Not provided._"),
        "",
        "## 2. Reason for the alert",
        "",
        report.get("reason_for_alert", "_Not provided._"),
        "",
    ]

    for heading, key in (
        ("3. Account information", "account_information"),
        ("4. Transaction activity", "activity_analysis"),
        ("5. Counterparty assessment", "counterparty_assessment"),
        ("6. Model risk score and explanation", "model_explanation"),
    ):
        lines += [f"## {heading}", "", report.get(key) or "_Not provided._", ""]

    lines += ["## 7. Findings", ""]
    findings = report.get("findings", [])
    if not findings:
        lines += ["_No findings were recorded._", ""]
    else:
        lines += ["| Type | Statement | Evidence |", "|---|---|---|"]
        for finding in findings:
            citations = ", ".join(f"`{eid}`" for eid in finding.get("evidence_ids", []))
            statement = str(finding.get("statement", "")).replace("|", "\\|")
            lines.append(
                f"| {_KIND_LABEL.get(finding.get('kind'), finding.get('kind'))} "
                f"| {statement} | {citations or '—'} |"
            )
        lines.append("")

    lines += ["## 8. Alternative explanations", ""]
    lines += _bullets(
        report.get("alternative_explanations", []),
        "No alternative explanations were identified.",
    )
    lines += ["", "## 9. Missing information and limitations", ""]
    lines += _bullets(report.get("limitations", []), "No limitations were recorded.")
    lines += ["", "## 10. Recommended next investigative steps", ""]
    lines += _bullets(
        report.get("recommended_next_steps", []),
        "No next steps were proposed.",
    )

    lines += ["", "## 11. Evidence references", ""]
    evidence_ids = report.get("evidence_ids", [])
    lines += _bullets(
        [f"`{eid}`" for eid in evidence_ids], "No evidence was recorded for this case."
    )

    lines += ["", "## 12. Verification", ""]
    if not verification:
        lines += ["_No verification record is available for this report._"]
    else:
        escr = verification.get("escr")
        validity = verification.get("reference_validity_rate")
        lines += [
            f"- Verifiable factual claims: {verification.get('verifiable_count', 0)}",
            f"- Fully supported: {verification.get('supported_count', 0)}",
            "- Evidence-supported claim rate: "
            + (f"{escr:.1f}%" if escr is not None else "undefined (no verifiable claims)"),
            "- Valid evidence references: "
            + (f"{validity * 100:.1f}%" if validity is not None else "no citations made"),
        ]
        problems = verification.get("reference_problems", [])
        if problems:
            lines += ["", "**Citation problems:**"]
            lines += [f"- `{p['evidence_id']}` — {p['detail']}" for p in problems]
        unsupported = [
            claim
            for claim in verification.get("claims", [])
            if claim.get("status") != "supported"
        ]
        if unsupported:
            lines += ["", "**Claims not fully supported:**"]
            lines += [
                f"- _{claim['status']}_ — {claim['claim']} ({claim['reason']})"
                for claim in unsupported
            ]

    lines += ["", "## 13. Human approval", "", _approval_line(report), ""]
    return "\n".join(lines)


def _approval_line(report: dict[str, Any]) -> str:
    status = report.get("review_status", "awaiting_review")
    if status == "approved":
        return "This report was reviewed and **approved** by a human analyst."
    if status == "rejected":
        return "This report was reviewed and **rejected** by a human analyst."
    if status == "revision_requested":
        return "A human analyst **requested revisions** to this report."
    return (
        "This report is a **draft awaiting human review**. It has not been approved "
        "and no conclusion in it is final."
    )
