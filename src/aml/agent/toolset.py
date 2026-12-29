"""The tools an investigation may call, as a closed set.

The graph never reaches the data directly. It goes through a toolset whose
method names *are* the permission list: there is no dynamic dispatch, no
pass-through, and nothing that takes a tool name the model invented.

Two implementations share one interface. :class:`ServiceToolset` calls the
:class:`~aml.mcp_server.service.InvestigationService` in-process, which is what
the tests and the CLI use. An MCP-backed implementation talks to the same
service over stdio for the deployed configuration. The graph cannot tell them
apart, so a test exercises the same code path a real run does.

Every call returns a :class:`ToolOutcome` rather than raising. A node needs to
record that a retrieval failed and carry on with a narrower report — an
exception would abort the investigation, and an investigation that cannot
tolerate a missing tool result is not usable on real data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from aml.agent.state import ToolCallRecord
from aml.mcp_server.policy import POLICY_TOPICS
from aml.mcp_server.service import InvestigationService

#: Tools the planner may schedule. Anything outside this set is rejected before
#: it reaches the toolset, so a hallucinated tool name is a validation error
#: rather than an attempted call.
ALLOWED_TOOLS: tuple[str, ...] = (
    "get_account_profile",
    "get_transaction_summary",
    "get_transactions",
    "get_counterparties",
    "get_account_network",
    "analyze_behavior",
    "get_model_explanation",
    "retrieve_policy",
)

#: Retrieved for every case regardless of what the planner proposes. A report
#: cannot describe an account without these, and leaving them to the model's
#: judgement means some reports silently omit the account's own activity.
MANDATORY_TOOLS: tuple[str, ...] = (
    "get_account_profile",
    "get_transaction_summary",
    "get_counterparties",
    "analyze_behavior",
)


@dataclass(frozen=True)
class ToolOutcome:
    """What one tool call produced."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    evidence_id: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_record(self) -> ToolCallRecord:
        return ToolCallRecord(
            tool=self.tool,
            arguments=self.arguments,
            evidence_id=self.evidence_id,
            ok=self.ok,
            error=self.error,
        )


class InvestigationToolset(Protocol):
    """What the graph is allowed to ask for."""

    def call(self, tool: str, case_id: str, **arguments: Any) -> ToolOutcome: ...


class ServiceToolset:
    """In-process toolset over :class:`InvestigationService`."""

    def __init__(self, service: InvestigationService):
        self.service = service

    def call(self, tool: str, case_id: str, **arguments: Any) -> ToolOutcome:
        """Dispatch one call against the closed set, never raising."""
        if tool not in ALLOWED_TOOLS:
            return ToolOutcome(
                tool=tool,
                arguments=arguments,
                ok=False,
                error=(
                    f"{tool!r} is not an available tool; available tools are "
                    f"{', '.join(ALLOWED_TOOLS)}"
                ),
            )
        method = getattr(self.service, tool)
        try:
            record = method(case_id, **arguments)
        except TypeError as exc:
            # Wrong arguments for a real tool: a planning error, recorded as one.
            return ToolOutcome(
                tool=tool, arguments=arguments, ok=False, error=f"invalid arguments: {exc}"
            )
        except Exception as exc:
            return ToolOutcome(
                tool=tool,
                arguments=arguments,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ToolOutcome(
            tool=tool,
            arguments=arguments,
            ok=not record.is_error,
            evidence_id=record.evidence_id,
            result=record.result,
            error=record.error,
        )


def validate_plan(proposed: list[str]) -> tuple[list[str], list[str]]:
    """Split a proposed tool list into the runnable part and the rejected part.

    The mandatory tools are prepended and duplicates dropped, so the planner can
    neither skip the baseline nor pad the budget by repeating a call.
    """
    ordered: list[str] = list(MANDATORY_TOOLS)
    rejected: list[str] = []
    for tool in proposed:
        name = (tool or "").strip()
        if name in ALLOWED_TOOLS:
            if name not in ordered:
                ordered.append(name)
        elif name:
            rejected.append(name)
    return ordered, rejected


def default_arguments(tool: str, state: dict) -> dict[str, Any]:
    """Arguments for one planned tool.

    Fixed per tool rather than proposed by the model: the only free parameters
    these tools have are result caps and a policy topic, and letting a model set
    them buys nothing while adding a way to request 100,000 rows.
    """
    if tool == "get_transactions":
        return {"max_rows": 50}
    if tool == "get_counterparties":
        return {"max_rows": 50}
    if tool == "get_account_network":
        return {"hops": 1, "max_nodes": 40}
    if tool == "get_model_explanation":
        triggering = state.get("triggering_transaction_ids") or []
        if not triggering:
            return {}
        return {"transaction_id": triggering[0], "top_n": 8}
    if tool == "retrieve_policy":
        return {"topic": POLICY_TOPICS[0]}
    return {}


class McpToolset:
    """Toolset that reaches the same tools over MCP stdio.

    The plan's deployed configuration: the agent talks to the evidence server as
    a separate process, so the data access really is out-of-process and the
    tool surface really is the MCP schema rather than a Python object the graph
    happens to hold.

    Identical contract to :class:`ServiceToolset`, including returning a failed
    :class:`ToolOutcome` rather than raising — a transport error is just another
    tool failure as far as an investigation is concerned.

    The MCP client is async; the graph is sync. Rather than make every node
    async for one call site, each call is run to completion on a private event
    loop owned by this toolset.
    """

    def __init__(self, session_factory):
        """``session_factory`` is an async context manager yielding a session."""
        self._session_factory = session_factory

    def call(self, tool: str, case_id: str, **arguments: Any) -> ToolOutcome:
        if tool not in ALLOWED_TOOLS:
            return ToolOutcome(
                tool=tool,
                arguments=arguments,
                ok=False,
                error=(
                    f"{tool!r} is not an available tool; available tools are "
                    f"{', '.join(ALLOWED_TOOLS)}"
                ),
            )
        import asyncio
        import json

        async def invoke() -> ToolOutcome:
            async with self._session_factory() as session:
                response = await session.call_tool(
                    tool, {"case_id": case_id, **arguments}
                )
                if getattr(response, "isError", False):
                    return ToolOutcome(
                        tool=tool,
                        arguments=arguments,
                        ok=False,
                        error=_text_of(response) or "the tool reported an error",
                    )
                payload = json.loads(_text_of(response) or "{}")
                return ToolOutcome(
                    tool=tool,
                    arguments=arguments,
                    ok=True,
                    evidence_id=payload.get("evidence_id"),
                    result=payload.get("result", {}),
                )

        try:
            return asyncio.run(invoke())
        except Exception as exc:
            return ToolOutcome(
                tool=tool,
                arguments=arguments,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )


def _text_of(response: Any) -> str | None:
    """First text block of an MCP tool response, if any."""
    for item in getattr(response, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            return text
    return None
