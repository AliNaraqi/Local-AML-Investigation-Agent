"""The full reporting pipeline: draft -> verify -> revise -> render.

Exercises the three gates together against a real ledger and a real graph,
rather than each in isolation, so a change that makes two of them disagree
shows up here.
"""

from datetime import datetime
from pathlib import Path

import pytest
from langgraph.types import Command

from aml.agent.llm import ClaimJudgement, ScriptedLLM
from aml.agent.nodes import InvestigationNodes
from aml.agent.state import new_state
from aml.agent.toolset import ServiceToolset
from aml.agent.workflow import compile_workflow
from aml.evidence.ledger import EvidenceLedger
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.service import CaseRegistration, InvestigationService
from aml.reporting.render import render_markdown
from aml.reporting.schema import InvestigationReport, ReportFinding

ACCOUNT = "21174:800737690"


@pytest.fixture
def run(raw_dir: Path, out_dir: Path, tmp_path: Path):
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    ledger = EvidenceLedger(tmp_path / "evidence.sqlite")
    service = InvestigationService(out_dir / "HI-Small", ledger, dataset_version="HI-Small@test")
    service.register_case(
        CaseRegistration(
            case_id="CASE-001",
            account_id=ACCOUNT,
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
        )
    )

    def go(findings, judgements=None):
        report = InvestigationReport(
            case_id="CASE-001",
            account_id=ACCOUNT,
            window_start="2022-09-01T00:00:00",
            window_end="2022-09-08T00:00:00",
            executive_summary="The account was alerted for review.",
            reason_for_alert="A transaction scored above the threshold.",
            limitations=["No KYC data exists in this dataset."],
            findings=findings,
        )
        llm = ScriptedLLM(drafts=[report], judgements=judgements or [])
        graph, close = compile_workflow(
            InvestigationNodes(llm, ServiceToolset(service), ledger)
        )
        config = {"configurable": {"thread_id": "CASE-001"}}
        try:
            graph.invoke(
                new_state(
                    case_id="CASE-001",
                    account_id=ACCOUNT,
                    window_start="2022-09-01T00:00:00",
                    window_end="2022-09-08T00:00:00",
                    alert_score=0.95,
                    model_name="xgboost",
                ),
                config,
            )
            graph.invoke(Command(resume="approve"), config)
            return graph.get_state(config).values
        finally:
            close()

    return go


def test_a_true_figure_survives_to_an_approved_report(run):
    """The fixture account really did make 2 transactions in the window."""
    state = run(
        [
            ReportFinding(
                statement="The account made 2 transactions.",
                kind="fact",
                evidence_ids=["CASE-001-E-002"],
            )
        ],
        [ClaimJudgement(status="supported", reason="matches the verified summary")],
    )
    assert state["review_status"] == "approved"
    assert state["verification"]["escr"] == 100.0

    markdown = render_markdown(state["draft_report"], state["verification"])
    assert "| Fact | The account made 2 transactions. | `CASE-001-E-002` |" in markdown
    assert "Evidence-supported claim rate: 100.0%" in markdown
    assert "approved** by a human analyst" in markdown


def test_a_fabricated_figure_never_reaches_an_approved_report(run):
    """End to end: invented arithmetic is removed, recorded, and visible."""
    state = run(
        [
            ReportFinding(
                statement="The account transferred USD 4,500,000 to offshore accounts.",
                kind="fact",
                evidence_ids=["CASE-001-E-002"],
            )
        ],
        [ClaimJudgement(status="supported", reason="should never be consulted")],
    )
    assert state["review_status"] == "approved"
    # The claim was removed from the report body...
    assert state["draft_report"]["findings"] == []
    # ...recorded as a limitation...
    assert any("contradicted it" in lim for lim in state["draft_report"]["limitations"])
    # ...and the verdict names the figure that could not be found.
    verdict = state["claim_verdicts"][0]
    assert verdict["status"] == "contradicted"
    assert "4,500,000" in verdict["reason"]

    markdown = render_markdown(state["draft_report"], state["verification"])
    assert "4,500,000" not in markdown.split("## 9.")[0]  # not in the findings table
    assert "Claims not fully supported" in markdown


def test_escr_falls_when_only_some_claims_hold(run):
    state = run(
        [
            ReportFinding(
                statement="The account made 2 transactions.",
                kind="fact",
                evidence_ids=["CASE-001-E-002"],
            ),
            ReportFinding(
                statement="The account moved USD 912,000.",
                kind="fact",
                evidence_ids=["CASE-001-E-002"],
            ),
        ],
        [ClaimJudgement(status="supported", reason="ok")] * 2,
    )
    verification = state["verification"]
    assert verification["verifiable_count"] == 2
    assert verification["supported_count"] == 1
    assert verification["escr"] == 50.0


def test_a_report_with_no_factual_claims_has_undefined_escr(run):
    state = run(
        [ReportFinding(statement="This may warrant review.", kind="hypothesis")],
        [],
    )
    assert state["verification"]["escr"] is None
    markdown = render_markdown(state["draft_report"], state["verification"])
    assert "undefined (no verifiable claims)" in markdown
