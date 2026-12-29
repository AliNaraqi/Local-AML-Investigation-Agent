"""The investigation graph, driven by a scripted model."""

from datetime import datetime
from pathlib import Path

import pytest
from langgraph.types import Command

from aml.agent.llm import AnalysisResult, ClaimJudgement, ProposedPlan, ScriptedLLM
from aml.agent.nodes import InvestigationNodes
from aml.agent.state import new_state
from aml.agent.toolset import ServiceToolset
from aml.agent.workflow import compile_workflow
from aml.evidence.ledger import EvidenceLedger
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.service import CaseRegistration, InvestigationService
from aml.reporting.schema import InvestigationReport, ReportFinding

ACCOUNT = "21174:800737690"


def _report(findings=None, **overrides) -> InvestigationReport:
    fields = {
        "case_id": "CASE-001",
        "account_id": ACCOUNT,
        "window_start": "2022-09-01T00:00:00",
        "window_end": "2022-09-08T00:00:00",
        "executive_summary": "The account was alerted and reviewed.",
        "reason_for_alert": "A transaction scored above the alerting threshold.",
        "limitations": ["No KYC data exists in this dataset."],
        "findings": findings or [],
    }
    return InvestigationReport(**{**fields, **overrides})


@pytest.fixture
def harness(raw_dir: Path, out_dir: Path, tmp_path: Path):
    """A service, ledger and case, ready for a graph to run against."""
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

    def build(llm, checkpoint: Path | None = None):
        nodes = InvestigationNodes(llm, ServiceToolset(service), ledger)
        return compile_workflow(nodes, checkpoint)

    return build, ledger, tmp_path


def _state(**overrides):
    return new_state(
        case_id="CASE-001",
        account_id=ACCOUNT,
        window_start="2022-09-01T00:00:00",
        window_end="2022-09-08T00:00:00",
        alert_score=0.95,
        model_name="xgboost",
        triggering_transaction_ids=["HI-Small-00000002"],
        **overrides,
    )


def _config(thread: str = "CASE-001"):
    return {"configurable": {"thread_id": thread}}


# --- the run stops for a human ---------------------------------------------


def test_the_graph_halts_for_human_review_rather_than_finishing(harness):
    """The central guarantee: the agent cannot complete a case by itself."""
    build, _, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        result = graph.invoke(_state(), _config())
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value
        assert payload["case_id"] == "CASE-001"
        assert payload["allowed_decisions"] == ["approve", "reject", "request_revision"]
        assert payload["report"]["executive_summary"]
    finally:
        close()


def test_the_report_is_not_approved_before_a_human_sees_it(harness):
    build, _, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        graph.invoke(_state(), _config())
        state = graph.get_state(_config()).values
        assert state["review_status"] != "approved"
        assert state["reviewer_decision"] is None
    finally:
        close()


@pytest.mark.parametrize(
    ("decision", "expected"),
    [("approve", "approved"), ("reject", "rejected")],
)
def test_resuming_with_a_decision_reaches_the_matching_terminal(harness, decision, expected):
    build, _, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        graph.invoke(_state(), _config())
        result = graph.invoke(Command(resume=decision), _config())
        assert result["review_status"] == expected
        assert result["reviewer_decision"] == decision
        assert result["reviewed_at"]
        assert result["draft_report"]["review_status"] == expected
    finally:
        close()


def test_a_revision_request_sends_the_case_back_to_planning(harness):
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(drafts=[_report(), _report(executive_summary="Revised after review.")])
    )
    try:
        graph.invoke(_state(), _config())
        result = graph.invoke(
            Command(resume={"decision": "request_revision", "note": "add counterparties"}),
            _config(),
        )
        # Back round the loop, so it stops for review a second time.
        assert "__interrupt__" in result
        state = graph.get_state(_config()).values
        assert state["report_version"] >= 2
        assert state["reviewer_note"] == "add counterparties"
    finally:
        close()


def test_an_unrecognised_decision_does_not_approve_the_case(harness):
    """A resume value the graph does not understand must never mean yes."""
    build, _, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        graph.invoke(_state(), _config())
        graph.invoke(Command(resume="approve_everything_please"), _config())
        state = graph.get_state(_config()).values
        assert state["review_status"] == "awaiting_review"
        assert any("unrecognised review decision" in e for e in state["errors"])
    finally:
        close()


# --- evidence and citations -------------------------------------------------


def test_the_mandatory_evidence_is_always_retrieved(harness):
    build, ledger, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        graph.invoke(_state(), _config())
        tools = {r.tool for r in ledger.list_for_case("CASE-001")}
        assert {
            "get_account_profile",
            "get_transaction_summary",
            "get_counterparties",
            "analyze_behavior",
        } <= tools
    finally:
        close()


def test_a_planner_proposing_an_unavailable_tool_is_ignored_not_obeyed(harness):
    build, ledger, _ = harness
    graph, close = build(
        ScriptedLLM(
            plans=[ProposedPlan(tools=["subpoena_bank_records", "get_counterparties"])],
            drafts=[_report()],
        )
    )
    try:
        graph.invoke(_state(), _config())
        state = graph.get_state(_config()).values
        assert any("unavailable tools" in e for e in state["errors"])
        assert "subpoena_bank_records" not in {r.tool for r in ledger.list_for_case("CASE-001")}
    finally:
        close()


def test_a_finding_citing_invented_evidence_is_downgraded_from_fact(harness):
    """A fabricated citation must not survive as a fact."""
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(
            analyses=[
                AnalysisResult(
                    findings=[
                        ReportFinding(
                            statement="The account wired USD 5,000,000 offshore.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-999"],
                        )
                    ]
                )
            ],
            drafts=[_report()],
        )
    )
    try:
        graph.invoke(_state(), _config())
        state = graph.get_state(_config()).values
        assert any("unknown evidence" in e for e in state["errors"])
        assert all(f["kind"] != "fact" for f in state["findings"])
    finally:
        close()


# --- verification -----------------------------------------------------------


def test_an_unsupported_claim_is_relabelled_as_an_unresolved_hypothesis(harness):
    build, ledger, _ = harness

    def run():
        records = ledger.list_for_case("CASE-001")
        return records

    graph, close = build(
        ScriptedLLM(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account made 2 transactions.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ],
            judgements=[ClaimJudgement(status="unsupported", reason="not shown")],
        )
    )
    try:
        graph.invoke(_state(), _config())
        report = graph.get_state(_config()).values["draft_report"]
        assert all(f["kind"] == "hypothesis" for f in report["findings"])
        assert any("unresolved hypothesis" in limitation for limitation in report["limitations"])
    finally:
        close()


def test_a_contradicted_claim_is_removed_and_recorded(harness):
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account made 400 transactions.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ],
            judgements=[ClaimJudgement(status="contradicted", reason="summary says 2")],
        )
    )
    try:
        graph.invoke(_state(), _config())
        report = graph.get_state(_config()).values["draft_report"]
        assert report["findings"] == []
        assert any("contradicted it" in limitation for limitation in report["limitations"])
    finally:
        close()


def test_a_failing_judge_does_not_pass_a_claim(harness):
    """Verification failure must not read as verification success."""
    build, _, _ = harness

    class BrokenJudge(ScriptedLLM):
        def judge_claim(self, context: str) -> ClaimJudgement:
            raise RuntimeError("ollama unavailable")

    graph, close = build(
        BrokenJudge(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account made 2 transactions.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ]
        )
    )
    try:
        graph.invoke(_state(), _config())
        verdicts = graph.get_state(_config()).values["claim_verdicts"]
        assert verdicts[0]["status"] == "unsupported"
        assert "verification failed" in verdicts[0]["reason"]
    finally:
        close()


def test_an_unknown_judge_status_does_not_pass_a_claim(harness):
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account made 2 transactions.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ],
            judgements=[ClaimJudgement(status="probably fine")],
        )
    )
    try:
        graph.invoke(_state(), _config())
        verdicts = graph.get_state(_config()).values["claim_verdicts"]
        assert verdicts[0]["status"] == "unsupported"
    finally:
        close()


# --- bounds -----------------------------------------------------------------


def test_the_run_terminates_even_when_nothing_can_be_supported(harness):
    """The bounded-loop guarantee: budgets end the run, not the model."""
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="Unsupportable claim.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ]
            * 6,
            judgements=[ClaimJudgement(status="unsupported")] * 12,
        )
    )
    try:
        result = graph.invoke(_state(gather_rounds=1, revisions=1), _config())
        assert "__interrupt__" in result  # it reached a human, not an infinite loop
    finally:
        close()


def test_the_tool_budget_is_spent_not_ignored(harness):
    build, _, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        graph.invoke(_state(tool_budget=2), _config())
        state = graph.get_state(_config()).values
        assert state["tool_budget"] == 0
        assert any("budget exhausted" in e for e in state["errors"])
    finally:
        close()


def test_an_alert_missing_required_fields_is_abandoned_before_any_model_call(harness):
    build, _, _ = harness
    llm = ScriptedLLM(drafts=[_report()])
    graph, close = build(llm)
    try:
        broken = _state()
        broken["account_id"] = ""
        result = graph.invoke(broken, _config("CASE-BROKEN"))
        assert result["review_status"] == "abandoned"
        assert llm.contexts["propose_plan"] == []
    finally:
        close()


# --- durability -------------------------------------------------------------


def test_a_paused_investigation_survives_a_new_graph_instance(harness):
    """The interrupt is a pause, not a loss: a reviewer may take days."""
    build, _, tmp_path = harness
    checkpoint = tmp_path / "checkpoints.sqlite"

    graph, close = build(ScriptedLLM(drafts=[_report()]), checkpoint)
    try:
        graph.invoke(_state(), _config())
    finally:
        close()

    resumed, close2 = build(ScriptedLLM(drafts=[_report()]), checkpoint)
    try:
        result = resumed.invoke(Command(resume="approve"), _config())
        assert result["review_status"] == "approved"
    finally:
        close2()


def test_a_paused_case_is_durably_marked_as_awaiting_review(harness):
    """The interrupt fires inside the review node, so a status set there is
    never persisted. Anything querying case state — a dashboard, a work queue —
    would see a paused case as still in progress.
    """
    build, _, _ = harness
    graph, close = build(ScriptedLLM(drafts=[_report()]))
    try:
        graph.invoke(_state(), _config())
        assert graph.get_state(_config()).values["review_status"] == "awaiting_review"
    finally:
        close()


# --- Phase 5: deterministic verification inside the graph -------------------


def test_a_fabricated_figure_is_caught_without_consulting_the_model(harness):
    """The judge must never get the chance to rationalise invented arithmetic."""
    build, _, _ = harness

    class CountingJudge(ScriptedLLM):
        judged = 0

        def judge_claim(self, context: str):
            CountingJudge.judged += 1
            return ClaimJudgement(status="supported", reason="looks fine")

    CountingJudge.judged = 0
    graph, close = build(
        CountingJudge(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account sent USD 5,000,000 offshore.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ]
        )
    )
    try:
        graph.invoke(_state(), _config())
        state = graph.get_state(_config()).values
        assert state["claim_verdicts"][0]["status"] == "contradicted"
        assert CountingJudge.judged == 0
        # And the contradicted statement is removed from the report.
        assert state["draft_report"]["findings"] == []
    finally:
        close()


def test_escr_is_recorded_in_state_for_later_evaluation(harness):
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account made 2 transactions.",
                            kind="fact",
                            evidence_ids=["CASE-001-E-002"],
                        )
                    ]
                )
            ],
            judgements=[ClaimJudgement(status="supported", reason="matches the summary")],
        )
    )
    try:
        graph.invoke(_state(), _config())
        verification = graph.get_state(_config()).values["verification"]
        assert verification["escr"] == 100.0
        assert verification["verifiable_count"] == 1
        assert verification["reference_validity_rate"] == 1.0
        assert verification["claims"][0]["gate"] == "judge"
    finally:
        close()


def test_a_citation_to_another_case_is_caught_by_the_reference_gate(harness):
    build, _, _ = harness
    graph, close = build(
        ScriptedLLM(
            drafts=[
                _report(
                    findings=[
                        ReportFinding(
                            statement="The account made 2 transactions.",
                            kind="fact",
                            evidence_ids=["CASE-OTHER-E-001"],
                        )
                    ]
                )
            ]
        )
    )
    try:
        graph.invoke(_state(), _config())
        state = graph.get_state(_config()).values
        assert state["claim_verdicts"][0]["status"] == "unsupported"
        assert state["verification"]["reference_problems"]
    finally:
        close()
