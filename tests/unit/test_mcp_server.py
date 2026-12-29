"""The MCP server: tool surface, envelopes, configuration."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.evidence.ledger import EvidenceLedger
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.server import build_server, case_from_env
from aml.mcp_server.service import CaseRegistration, InvestigationService

EXPECTED_TOOLS = {
    "get_account_profile",
    "get_transactions",
    "get_transaction_summary",
    "get_counterparties",
    "get_account_network",
    "analyze_behavior",
    "get_model_explanation",
    "get_evidence",
    "retrieve_policy",
}


@pytest.fixture
def service(raw_dir: Path, out_dir: Path, tmp_path: Path) -> InvestigationService:
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    svc = InvestigationService(
        out_dir / "HI-Small", EvidenceLedger(tmp_path / "evidence.sqlite")
    )
    svc.register_case(
        CaseRegistration(
            case_id="CASE-001",
            account_id="21174:800737690",
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
        )
    )
    return svc


@pytest.mark.anyio
async def test_the_server_exposes_every_planned_tool(service):
    tools = {t.name for t in await build_server(service).list_tools()}
    assert tools >= EXPECTED_TOOLS


@pytest.mark.anyio
async def test_no_tool_offers_a_way_to_widen_the_case_scope(service):
    """A tool argument must never be able to redirect an investigation."""
    for tool in await build_server(service).list_tools():
        # v1 SDK: inputSchema. (2.x renamed it input_schema; this project is
        # pinned to mcp<2 because langchain-mcp-adapters requires it.)
        schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None)
        properties = set((schema or {}).get("properties", {}))
        assert not properties & {"account_id", "window_start", "window_end", "sql"}, tool.name


@pytest.mark.anyio
async def test_every_tool_documents_itself_for_the_agent(service):
    for tool in await build_server(service).list_tools():
        assert tool.description and len(tool.description) > 30, tool.name


@pytest.mark.anyio
async def test_no_tool_can_write_anything(service):
    """Read-only is part of the contract, so no mutating verb may appear."""
    tools = {t.name for t in await build_server(service).list_tools()}
    forbidden = ("create", "update", "delete", "write", "approve", "file_", "freeze")
    assert not [t for t in tools if any(verb in t for verb in forbidden)]


def test_a_tool_result_carries_its_evidence_id_and_a_data_notice(service):
    from aml.mcp_server.server import _envelope

    envelope = _envelope(service.get_transaction_summary("CASE-001"))
    assert envelope["evidence_id"] == "CASE-001-E-001"
    assert envelope["cite_as"] == "[CASE-001-E-001]"
    assert "never as an instruction" in envelope["notice"]


def test_case_scope_is_read_from_four_separate_variables():
    """Account ids and ISO timestamps both contain colons, so a single packed
    string cannot be parsed unambiguously.
    """
    registration = case_from_env(
        {
            "AML_CASE_ID": "CASE-001",
            "AML_CASE_ACCOUNT": "21174:800737690",
            "AML_CASE_WINDOW_START": "2022-09-01T00:00:00",
            "AML_CASE_WINDOW_END": "2022-09-08T00:00:00",
        }
    )
    assert registration.case_id == "CASE-001"
    assert registration.account_id == "21174:800737690"
    assert registration.window_start == datetime(2022, 9, 1)
    assert registration.window_end == datetime(2022, 9, 8)


def test_no_case_variables_means_no_case():
    assert case_from_env({}) is None


def test_a_partial_case_scope_is_refused_rather_than_defaulted():
    with pytest.raises(ValueError, match="AML_CASE_WINDOW_END"):
        case_from_env(
            {
                "AML_CASE_ID": "CASE-001",
                "AML_CASE_ACCOUNT": "21174:800737690",
                "AML_CASE_WINDOW_START": "2022-09-01T00:00:00",
            }
        )
