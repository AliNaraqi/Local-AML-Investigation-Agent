"""The investigation's shared state.

One ``TypedDict`` carried through every node, checkpointed to SQLite after each
step so a run survives the process — which is what makes the human-review
interrupt a pause rather than a loss.

Three groups of fields earn their place:

- **Provenance** (case, account, window, model, alert): fixed at intake and
  never rewritten, so every later claim can be traced to the alert that caused
  the investigation.
- **Budgets** (tool calls, gather rounds, revisions): decremented as work
  happens. A bounded graph needs a bounded loop, and an agent that can retry
  forever will.
- **Honesty fields** (``missing_information``, ``alternative_explanations``,
  ``unresolved_claims``): first-class state rather than prose the model may or
  may not produce. A report must be able to say what it does not know, and that
  only happens reliably if there is somewhere to put it.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

#: Where the graph can be when it stops.
ReviewStatus = Literal[
    "in_progress",
    "awaiting_review",
    "approved",
    "rejected",
    "revision_requested",
    "abandoned",
]

#: What a human reviewer may decide. The agent may not produce these itself.
ReviewerDecision = Literal["approve", "reject", "request_revision"]


class ToolCallRecord(TypedDict):
    """One attempted retrieval, successful or not."""

    tool: str
    arguments: dict[str, Any]
    evidence_id: str | None
    ok: bool
    error: str | None


class Finding(TypedDict):
    """One statement the report will make, with what supports it."""

    statement: str
    evidence_ids: list[str]
    kind: Literal["fact", "inference", "hypothesis"]


class ClaimVerdict(TypedDict):
    """One verified claim."""

    claim: str
    status: Literal["supported", "partially_supported", "unsupported", "contradicted"]
    evidence_ids: list[str]
    reason: str


class InvestigationState(TypedDict, total=False):
    """Everything one investigation knows about itself."""

    # --- provenance, fixed at intake ---
    case_id: str
    thread_id: str
    account_id: str
    window_start: str
    window_end: str
    as_of: str
    alert_score: float
    alert_basis: str
    model_name: str
    model_version: str
    triggering_transaction_ids: list[str]
    dataset_version: str

    # --- work in progress ---
    plan: list[str]
    # Accumulated across gather rounds rather than replaced, so the ledger of
    # what was tried survives a loop back to Gather.
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    evidence_ids: Annotated[list[str], operator.add]
    findings: list[Finding]
    alternative_explanations: list[str]
    missing_information: list[str]

    # --- report and verification ---
    draft_report: dict[str, Any]
    report_version: int
    claim_verdicts: list[ClaimVerdict]
    unresolved_claims: list[str]
    # The full verification record: ESCR, per-claim gates, citation problems.
    # Kept whole so Phase 6 reads measurements rather than recomputing them from
    # a summary that has already thrown information away.
    verification: dict[str, Any]

    # --- budgets ---
    tool_budget: int
    gather_rounds_remaining: int
    revisions_remaining: int

    # --- review ---
    review_status: ReviewStatus
    reviewer_decision: ReviewerDecision | None
    reviewer_note: str | None
    reviewed_at: str | None

    # --- diagnostics ---
    errors: Annotated[list[str], operator.add]


#: Defaults for a fresh investigation. Budgets are deliberately small: the
#: evidence an account-window investigation needs is a handful of retrievals,
#: and a wide budget mostly buys repeated calls and a longer context.
DEFAULT_TOOL_BUDGET = 20
DEFAULT_GATHER_ROUNDS = 3
DEFAULT_REVISIONS = 2


def new_state(
    case_id: str,
    account_id: str,
    window_start: str,
    window_end: str,
    alert_score: float,
    model_name: str,
    triggering_transaction_ids: list[str] | None = None,
    dataset_version: str = "",
    alert_basis: str = "max_score",
    tool_budget: int = DEFAULT_TOOL_BUDGET,
    gather_rounds: int = DEFAULT_GATHER_ROUNDS,
    revisions: int = DEFAULT_REVISIONS,
) -> InvestigationState:
    """Build the starting state for one case."""
    return InvestigationState(
        case_id=case_id,
        thread_id=case_id,
        account_id=account_id,
        window_start=window_start,
        window_end=window_end,
        as_of=window_end,
        alert_score=alert_score,
        alert_basis=alert_basis,
        model_name=model_name,
        model_version=model_name,
        triggering_transaction_ids=list(triggering_transaction_ids or []),
        dataset_version=dataset_version,
        plan=[],
        tool_calls=[],
        evidence_ids=[],
        findings=[],
        alternative_explanations=[],
        missing_information=[],
        draft_report={},
        report_version=0,
        claim_verdicts=[],
        unresolved_claims=[],
        tool_budget=tool_budget,
        gather_rounds_remaining=gather_rounds,
        revisions_remaining=revisions,
        review_status="in_progress",
        reviewer_decision=None,
        reviewer_note=None,
        reviewed_at=None,
        errors=[],
    )
