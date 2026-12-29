"""Submitting a human review decision from the dashboard.

This is the only part of the dashboard that changes state, and it is the
approval gate the whole system is built around — so it does not write a status
anywhere. It resumes the paused LangGraph run with
``Command(resume=...)``, and the graph applies the decision through the same
node and the same validation a CLI resume would.

Three refusals, all deliberate:

- **An unknown decision is rejected before the graph is touched.** The set of
  decisions is closed; "looks fine" is not one.
- **A case that is not awaiting review is refused.** Re-approving an approved
  case, or approving one still mid-investigation, is a mistake worth surfacing
  rather than a no-op to absorb.
- **A reviewer identity is required.** An approval with no accountable name is
  the thing this gate exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The only decisions a human may submit.
DECISIONS = ("approve", "reject", "request_revision")

#: The only state from which a decision may be submitted.
REVIEWABLE_STATUS = "awaiting_review"


class ReviewError(RuntimeError):
    """A review submission that must not proceed."""


@dataclass(frozen=True)
class ReviewSubmission:
    """One reviewer's decision on one case."""

    case_id: str
    decision: str
    reviewer: str
    note: str | None = None

    def validate(self) -> None:
        if self.decision not in DECISIONS:
            raise ReviewError(
                f"{self.decision!r} is not a review decision; "
                f"expected one of {', '.join(DECISIONS)}"
            )
        if not self.reviewer or not self.reviewer.strip():
            raise ReviewError(
                "a reviewer name is required: an approval with nobody accountable "
                "for it is exactly what this gate exists to prevent"
            )
        if self.decision == "request_revision" and not (self.note or "").strip():
            raise ReviewError(
                "a revision request must say what to revise, or the next draft "
                "is a guess at what the reviewer wanted"
            )

    def to_resume_value(self) -> dict[str, Any]:
        """What the graph's interrupt receives."""
        annotated = f"[{self.reviewer}] {self.note}" if self.note else f"[{self.reviewer}]"
        return {"decision": self.decision, "note": annotated}


def submit_review(
    submission: ReviewSubmission,
    graph,
    current_status: str,
) -> dict[str, Any]:
    """Validate a decision and resume the graph with it.

    ``graph`` is a compiled workflow; it is passed in rather than built here so
    the dashboard owns the model and checkpointer configuration, and so this
    function is testable without either.
    """
    submission.validate()
    if current_status != REVIEWABLE_STATUS:
        raise ReviewError(
            f"case {submission.case_id} is {current_status!r}, not "
            f"{REVIEWABLE_STATUS!r}; only a case paused for review can be decided"
        )

    from langgraph.types import Command

    config = {"configurable": {"thread_id": submission.case_id}}
    graph.invoke(Command(resume=submission.to_resume_value()), config)
    return graph.get_state(config).values


def build_review_graph(
    dataset_dir: Path,
    ledger,
    llm,
    checkpoint_path: Path,
    model_path: Path | None = None,
):
    """Compile a workflow against an existing case store, for resuming only.

    The dashboard never starts an investigation — that is the CLI's job and
    takes minutes of inference. It only resumes one that is already paused, so
    the graph it builds needs a checkpointer and nothing else warm.
    """
    from aml.agent.nodes import InvestigationNodes
    from aml.agent.toolset import ServiceToolset
    from aml.agent.workflow import compile_workflow
    from aml.mcp_server.service import InvestigationService

    service = InvestigationService(
        dataset_dir, ledger, model_path=model_path
    )
    nodes = InvestigationNodes(llm, ServiceToolset(service), ledger)
    return compile_workflow(nodes, checkpoint_path)
