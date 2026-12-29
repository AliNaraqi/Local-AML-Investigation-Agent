"""The closed tool set."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.agent.toolset import (
    ALLOWED_TOOLS,
    MANDATORY_TOOLS,
    ServiceToolset,
    default_arguments,
    validate_plan,
)
from aml.evidence.ledger import EvidenceLedger
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.service import CaseRegistration, InvestigationService


@pytest.fixture
def toolset(raw_dir: Path, out_dir: Path, tmp_path: Path) -> ServiceToolset:
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    service = InvestigationService(
        out_dir / "HI-Small", EvidenceLedger(tmp_path / "evidence.sqlite")
    )
    service.register_case(
        CaseRegistration(
            case_id="CASE-001",
            account_id="21174:800737690",
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
        )
    )
    return ServiceToolset(service)


def test_a_successful_call_returns_an_evidence_id(toolset):
    outcome = toolset.call("get_transaction_summary", "CASE-001")
    assert outcome.ok
    assert outcome.evidence_id == "CASE-001-E-001"
    assert outcome.result["transaction_count"] == 2


def test_an_unknown_tool_is_refused_without_being_called(toolset):
    """A hallucinated tool name must not reach any dispatch."""
    outcome = toolset.call("execute_sql", "CASE-001", query="SELECT 1")
    assert not outcome.ok
    assert "not an available tool" in outcome.error
    assert outcome.evidence_id is None
    assert toolset.service.ledger.list_for_case("CASE-001") == []


def test_a_failing_tool_returns_an_outcome_rather_than_raising(toolset):
    """An investigation must survive one tool failing."""
    outcome = toolset.call("get_account_network", "CASE-001", hops=9)
    assert not outcome.ok
    assert "hop" in outcome.error


def test_bad_arguments_are_reported_as_a_planning_error(toolset):
    outcome = toolset.call("get_transaction_summary", "CASE-001", nonsense=1)
    assert not outcome.ok
    assert "invalid arguments" in outcome.error


def test_an_unregistered_case_is_an_outcome_not_a_crash(toolset):
    outcome = toolset.call("get_transaction_summary", "CASE-999")
    assert not outcome.ok
    assert "CASE-999" in outcome.error


def test_outcomes_convert_to_state_records(toolset):
    record = toolset.call("get_transaction_summary", "CASE-001").to_record()
    assert record["tool"] == "get_transaction_summary"
    assert record["ok"] is True
    assert record["evidence_id"]


# --- plan validation --------------------------------------------------------


def test_the_mandatory_baseline_is_always_scheduled():
    ordered, _ = validate_plan([])
    assert ordered[: len(MANDATORY_TOOLS)] == list(MANDATORY_TOOLS)


def test_a_planner_cannot_skip_the_baseline():
    ordered, _ = validate_plan(["get_account_network"])
    for tool in MANDATORY_TOOLS:
        assert tool in ordered


def test_invented_tool_names_are_rejected_not_executed():
    ordered, rejected = validate_plan(["get_bank_statements", "subpoena_records"])
    assert rejected == ["get_bank_statements", "subpoena_records"]
    assert not set(rejected) & set(ordered)


def test_duplicates_cannot_pad_the_budget():
    ordered, _ = validate_plan(["get_transactions"] * 5)
    assert ordered.count("get_transactions") == 1


def test_every_allowed_tool_can_be_planned():
    ordered, rejected = validate_plan(list(ALLOWED_TOOLS))
    assert rejected == []
    assert set(ordered) == set(ALLOWED_TOOLS)


def test_blank_entries_are_ignored_rather_than_rejected():
    ordered, rejected = validate_plan(["", "  ", "get_transactions"])
    assert rejected == []
    assert "get_transactions" in ordered


# --- arguments --------------------------------------------------------------


def test_result_caps_are_fixed_not_model_supplied():
    """Otherwise a model can ask for 100,000 rows."""
    assert default_arguments("get_transactions", {})["max_rows"] == 50
    assert default_arguments("get_account_network", {})["hops"] == 1


def test_explanation_targets_the_triggering_transaction():
    args = default_arguments(
        "get_model_explanation", {"triggering_transaction_ids": ["HI-Small-00000002"]}
    )
    assert args["transaction_id"] == "HI-Small-00000002"


def test_explanation_has_no_target_when_no_transaction_triggered():
    assert default_arguments("get_model_explanation", {}) == {}


# --- MCP-backed toolset -----------------------------------------------------


class _FakeResponse:
    def __init__(self, text: str, is_error: bool = False):
        self.content = [type("Block", (), {"text": text})()]
        self.isError = is_error


class _FakeSession:
    """Minimal stand-in for an MCP client session."""

    def __init__(self, response=None, raises: Exception | None = None):
        self._response = response
        self._raises = raises
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self._raises:
            raise self._raises
        return self._response


def _factory(session):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def make():
        yield session

    return make


def test_the_mcp_toolset_unwraps_an_evidence_envelope():
    import json

    from aml.agent.toolset import McpToolset

    session = _FakeSession(
        _FakeResponse(
            json.dumps(
                {"evidence_id": "CASE-001-E-001", "result": {"transaction_count": 2}}
            )
        )
    )
    outcome = McpToolset(_factory(session)).call("get_transaction_summary", "CASE-001")
    assert outcome.ok
    assert outcome.evidence_id == "CASE-001-E-001"
    assert outcome.result["transaction_count"] == 2
    assert session.calls == [("get_transaction_summary", {"case_id": "CASE-001"})]


def test_the_mcp_toolset_rejects_an_unknown_tool_without_a_round_trip():
    from aml.agent.toolset import McpToolset

    session = _FakeSession(_FakeResponse("{}"))
    outcome = McpToolset(_factory(session)).call("execute_sql", "CASE-001")
    assert not outcome.ok
    assert session.calls == []


def test_a_transport_failure_is_a_tool_failure_not_a_crash():
    """An investigation must survive the evidence server going away."""
    from aml.agent.toolset import McpToolset

    session = _FakeSession(raises=ConnectionError("stdio closed"))
    outcome = McpToolset(_factory(session)).call("get_transaction_summary", "CASE-001")
    assert not outcome.ok
    assert "ConnectionError" in outcome.error


def test_a_tool_reported_error_is_surfaced():
    from aml.agent.toolset import McpToolset

    session = _FakeSession(_FakeResponse("hop limit exceeded", is_error=True))
    outcome = McpToolset(_factory(session)).call("get_account_network", "CASE-001")
    assert not outcome.ok
    assert "hop limit" in outcome.error


def test_both_toolsets_satisfy_the_same_protocol():
    """The graph must not be able to tell them apart."""
    import inspect

    from aml.agent.toolset import McpToolset

    assert inspect.signature(McpToolset.call) == inspect.signature(ServiceToolset.call)
