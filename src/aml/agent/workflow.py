"""The investigation graph.

Explicit nodes and bounded branching, not an autonomous loop. Every edge out of
``verify`` is guarded by a budget, so the worst case is a report that says what
it could not establish — never a run that gathers forever.

::

    intake -> plan -> gather -> analyze -> draft -> verify
                        ^                             |
                        |  unresolved claims and       |
                        |  gather rounds remain        |
                        +-----------------------------+
                                                      |
                        revise <-- unresolved, no rounds left
                          |                           |
                          +-------> finalize <--------+ (nothing unresolved)
                                       |
                                       v
                      review (interrupt) --approve--> approved
                          ^            --reject--> rejected
                          |            --request_revision--> plan
                          +------------ unrecognised: ask again
                          (the graph stops here until a human resumes it)

The human-review step is a LangGraph ``interrupt``. The run halts, its state is
already checkpointed to SQLite, and resuming with ``Command(resume=...)`` on the
same thread id continues from exactly there — which is why the reviewer's
decision cannot be fabricated by the model: it arrives from outside the graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from aml.agent.nodes import InvestigationNodes
from aml.agent.state import InvestigationState

#: The review payload a human is shown when the graph interrupts.
REVIEW_PROMPT = (
    "This draft is ready for analyst review. Reply with one of: "
    "approve, reject, or request_revision (with an optional note)."
)


def _after_intake(state: InvestigationState) -> Literal["plan", "abandoned"]:
    return "abandoned" if state.get("review_status") == "abandoned" else "plan"


def _after_draft(state: InvestigationState) -> Literal["verify", "abandoned"]:
    return "abandoned" if state.get("review_status") == "abandoned" else "verify"


def _after_verify(state: InvestigationState) -> Literal["gather", "revise", "finalize"]:
    """Bounded branching: more evidence, a revision, or a human.

    Gathering again is only worth it if there is budget *and* an unexplored
    tool; otherwise a second pass re-reads the same evidence and reaches the
    same verdict, burning a round to no effect.
    """
    if not state.get("unresolved_claims"):
        return "finalize"
    called = {record["tool"] for record in state.get("tool_calls", [])}
    unexplored = [tool for tool in state.get("plan", []) if tool not in called]
    if (
        state.get("gather_rounds_remaining", 0) > 0
        and state.get("tool_budget", 0) > 0
        and unexplored
    ):
        return "gather"
    return "revise"


def _after_review(
    state: InvestigationState,
) -> Literal["approved", "rejected", "plan", "review"]:
    """Route on the human's decision, and only on a decision it recognises.

    An unrecognised resume value routes back to ``review``, which interrupts
    again and asks. The alternative — treating it as a revision request — would
    re-run the whole investigation because somebody typed the wrong word, and
    treating it as anything else would be inventing a decision a human did not
    make.
    """
    decision = state.get("reviewer_decision")
    if decision == "approve":
        return "approved"
    if decision == "reject":
        return "rejected"
    if decision == "request_revision":
        return "plan"
    return "review"


def build_workflow(nodes: InvestigationNodes) -> StateGraph:
    """Assemble the graph. Compile it with a checkpointer to run it."""
    graph = StateGraph(InvestigationState)

    graph.add_node("intake", nodes.intake)
    graph.add_node("plan", nodes.plan)
    graph.add_node("gather", nodes.gather)
    graph.add_node("analyze", nodes.analyze)
    graph.add_node("draft", nodes.draft)
    graph.add_node("verify", nodes.verify)
    graph.add_node("revise", nodes.revise)
    # Its own node, not a line inside `review`: `interrupt` fires before a
    # status set in that node is ever written, so a paused case would stay
    # "in_progress" in the checkpoint and look active to anything querying it.
    graph.add_node("finalize", nodes.finalize_for_review)
    graph.add_node("review", _review_node(nodes))
    graph.add_node("approved", _terminal("approved"))
    graph.add_node("rejected", _terminal("rejected"))
    graph.add_node("abandoned", _terminal("abandoned"))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", _after_intake)
    graph.add_edge("plan", "gather")
    graph.add_edge("gather", "analyze")
    graph.add_edge("analyze", "draft")
    graph.add_conditional_edges("draft", _after_draft)
    graph.add_conditional_edges("verify", _after_verify)
    graph.add_edge("revise", "finalize")
    graph.add_edge("finalize", "review")
    graph.add_conditional_edges("review", _after_review)
    graph.add_edge("approved", END)
    graph.add_edge("rejected", END)
    graph.add_edge("abandoned", END)
    return graph


def _review_node(nodes: InvestigationNodes):
    """The human gate.

    ``interrupt`` suspends the run and surfaces the draft. Whatever comes back
    is a *human's* decision; the node validates it rather than trusting it, so a
    resume value of "approve_everything" is rejected instead of approving.
    """

    def review(state: InvestigationState) -> dict[str, Any]:
        response = interrupt(
            {
                "prompt": REVIEW_PROMPT,
                "case_id": state["case_id"],
                "account_id": state["account_id"],
                "report": state.get("draft_report", {}),
                "claim_verdicts": state.get("claim_verdicts", []),
                "unresolved_claims": state.get("unresolved_claims", []),
                "allowed_decisions": ["approve", "reject", "request_revision"],
            }
        )
        decision, note = _parse_review(response)
        if decision is None:
            # An unrecognised decision leaves the case awaiting review rather
            # than guessing. Guessing here would be guessing at an approval.
            return {
                "review_status": "awaiting_review",
                "reviewer_decision": None,
                "errors": [f"unrecognised review decision: {response!r}"],
            }
        return {
            **nodes.apply_review({**state, "reviewer_decision": decision}),
            "reviewer_decision": decision,
            "reviewer_note": note,
        }

    return review


def _parse_review(response: Any) -> tuple[str | None, str | None]:
    """Extract a decision and note from whatever the resume value was."""
    allowed = {"approve", "reject", "request_revision"}
    if isinstance(response, str):
        decision = response.strip().lower()
        return (decision if decision in allowed else None), None
    if isinstance(response, dict):
        decision = str(response.get("decision", "")).strip().lower()
        note = response.get("note")
        return (decision if decision in allowed else None), note
    return None, None


def _terminal(status: str):
    def node(_state: InvestigationState) -> dict[str, Any]:
        return {"review_status": status}

    return node


def compile_workflow(nodes: InvestigationNodes, checkpoint_path: Path | None = None):
    """Compile the graph with a durable SQLite checkpointer.

    Returns ``(compiled_graph, closer)``. The caller closes the connection;
    LangGraph's context-manager API would otherwise tie the graph's lifetime to
    a ``with`` block, which does not survive a process that pauses for a human.
    """
    import sqlite3

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.sqlite import SqliteSaver

    if checkpoint_path is None:
        return build_workflow(nodes).compile(checkpointer=InMemorySaver()), lambda: None

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(checkpoint_path), check_same_thread=False)
    compiled = build_workflow(nodes).compile(checkpointer=SqliteSaver(connection))
    return compiled, connection.close
