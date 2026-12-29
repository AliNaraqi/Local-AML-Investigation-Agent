"""Submitting a review decision."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.agent.llm import ScriptedLLM
from aml.agent.nodes import InvestigationNodes
from aml.agent.state import new_state
from aml.agent.toolset import ServiceToolset
from aml.agent.workflow import compile_workflow
from aml.dashboard.review import ReviewError, ReviewSubmission, submit_review
from aml.evidence.ledger import EvidenceLedger
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.service import CaseRegistration, InvestigationService
from aml.reporting.schema import InvestigationReport

ACCOUNT = "21174:800737690"


@pytest.fixture
def paused(raw_dir: Path, out_dir: Path, tmp_path: Path):
    """A real case paused at the review interrupt."""
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    ledger = EvidenceLedger(tmp_path / "evidence.sqlite")
    service = InvestigationService(out_dir / "HI-Small", ledger)
    service.register_case(
        CaseRegistration(
            case_id="CASE-001",
            account_id=ACCOUNT,
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
        )
    )
    report = InvestigationReport(
        case_id="CASE-001",
        account_id=ACCOUNT,
        window_start="2022-09-01T00:00:00",
        window_end="2022-09-08T00:00:00",
        executive_summary="The account was alerted for review.",
        reason_for_alert="A transaction scored above the threshold.",
        limitations=["No KYC data exists in this dataset."],
    )
    llm = ScriptedLLM(drafts=[report, report])
    graph, close = compile_workflow(
        InvestigationNodes(llm, ServiceToolset(service), ledger)
    )
    config = {"configurable": {"thread_id": "CASE-001"}}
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
    yield graph
    close()


# --- validation -------------------------------------------------------------


def test_an_unknown_decision_is_refused_before_the_graph_is_touched():
    with pytest.raises(ReviewError, match="not a review decision"):
        ReviewSubmission("CASE-001", "looks fine", "ali").validate()


def test_an_approval_requires_an_accountable_reviewer():
    """The whole point of the gate is that a person owns the decision."""
    with pytest.raises(ReviewError, match="reviewer name is required"):
        ReviewSubmission("CASE-001", "approve", "   ").validate()


def test_a_revision_request_must_say_what_to_revise():
    with pytest.raises(ReviewError, match="say what to revise"):
        ReviewSubmission("CASE-001", "request_revision", "ali", note="").validate()


def test_a_valid_approval_passes_validation():
    ReviewSubmission("CASE-001", "approve", "ali", note="Totals check out.").validate()


def test_the_reviewer_is_recorded_in_the_note_that_reaches_the_graph():
    value = ReviewSubmission("CASE-001", "approve", "ali", note="ok").to_resume_value()
    assert value["decision"] == "approve"
    assert "[ali]" in value["note"]


def test_a_decision_with_no_note_still_records_the_reviewer():
    value = ReviewSubmission("CASE-001", "reject", "ali").to_resume_value()
    assert value["note"] == "[ali]"


# --- submission -------------------------------------------------------------


def test_submitting_an_approval_resumes_the_graph(paused):
    state = submit_review(
        ReviewSubmission("CASE-001", "approve", "ali", note="Verified."),
        paused,
        current_status="awaiting_review",
    )
    assert state["review_status"] == "approved"
    assert state["reviewer_decision"] == "approve"
    assert "[ali]" in state["reviewer_note"]
    assert state["draft_report"]["review_status"] == "approved"


def test_submitting_a_rejection_resumes_the_graph(paused):
    state = submit_review(
        ReviewSubmission("CASE-001", "reject", "ali", note="Insufficient."),
        paused,
        current_status="awaiting_review",
    )
    assert state["review_status"] == "rejected"


def test_a_case_not_awaiting_review_cannot_be_decided(paused):
    """Approving a case mid-investigation, or twice, is a mistake to surface."""
    with pytest.raises(ReviewError, match="only a case paused for review"):
        submit_review(
            ReviewSubmission("CASE-001", "approve", "ali"),
            paused,
            current_status="in_progress",
        )


def test_an_already_approved_case_cannot_be_approved_again(paused):
    submit_review(
        ReviewSubmission("CASE-001", "approve", "ali", note="ok"),
        paused,
        current_status="awaiting_review",
    )
    with pytest.raises(ReviewError, match="not 'awaiting_review'"):
        submit_review(
            ReviewSubmission("CASE-001", "approve", "ali", note="again"),
            paused,
            current_status="approved",
        )


def test_the_dashboard_writes_no_status_itself(paused):
    """The decision must travel through the graph, not around it."""
    import inspect

    import aml.dashboard.review as module

    source = inspect.getsource(module)
    assert "review_status" not in source.replace("REVIEWABLE_STATUS", "")
    assert "Command(resume=" in source
