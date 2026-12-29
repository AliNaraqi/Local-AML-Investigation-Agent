"""The investigation graph's nodes.

Each node is a plain function from state to a state update, so it can be tested
without a graph, a model, or a database. The LLM and the toolset arrive by
dependency injection rather than import, which is what lets the graph tests run
real node logic against deterministic text.

Where the model is allowed to decide, the decision is validated before it has
any effect: a proposed plan is filtered against the closed tool set, an analysis
is checked for citing evidence that exists in this case, and a draft is a
schema-validated object before it is stored.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from aml.agent.llm import InvestigationLLM
from aml.agent.prompts import (
    ANALYZE_INSTRUCTIONS,
    DRAFT_INSTRUCTIONS,
    JUDGE_INSTRUCTIONS,
    PLAN_INSTRUCTIONS,
    SYSTEM_RULES,
)
from aml.agent.state import ClaimVerdict, Finding, InvestigationState
from aml.agent.toolset import (
    ALLOWED_TOOLS,
    InvestigationToolset,
    default_arguments,
    validate_plan,
)
from aml.reporting.schema import InvestigationReport
from aml.reporting.verification import verify_report

#: Every status a claim judgement may carry.
CLAIM_STATUSES = ("supported", "partially_supported", "unsupported", "contradicted")

#: Claim statuses that leave a report not ready for review.
UNSATISFACTORY = ("unsupported", "contradicted")

#: How much of one evidence result to put in a prompt. An 8B model with an 8k
#: context cannot hold five full transaction listings, and truncating here is
#: visible, whereas letting the context overflow silently drops the oldest
#: evidence — which is usually the account profile.
_EVIDENCE_CHARS = 1_400


def _format_evidence(service_results: list[tuple[str, str, dict]]) -> str:
    """Render evidence for a prompt, marked with its id and truncation."""
    blocks = []
    for evidence_id, tool, result in service_results:
        body = str(result)
        if len(body) > _EVIDENCE_CHARS:
            body = body[:_EVIDENCE_CHARS] + " ...[truncated]"
        blocks.append(f"[{evidence_id}] ({tool})\n{body}")
    return "\n\n".join(blocks) if blocks else "(no evidence was retrieved)"


class InvestigationNodes:
    """Node implementations bound to one toolset, ledger and model."""

    def __init__(self, llm: InvestigationLLM, toolset: InvestigationToolset, ledger):
        self.llm = llm
        self.toolset = toolset
        self.ledger = ledger

    # --- helpers ------------------------------------------------------------

    def _evidence_for(self, state: InvestigationState) -> list[tuple[str, str, dict]]:
        """Load this case's successful evidence, newest last."""
        records = self.ledger.list_for_case(state["case_id"])
        return [(r.evidence_id, r.tool, r.result) for r in records if not r.is_error]

    def _known_evidence_ids(self, state: InvestigationState) -> set[str]:
        return {r.evidence_id for r in self.ledger.list_for_case(state["case_id"])}

    # --- nodes --------------------------------------------------------------

    def intake(self, state: InvestigationState) -> dict[str, Any]:
        """Validate the alert before any model sees it."""
        missing = [
            field
            for field in ("case_id", "account_id", "window_start", "window_end")
            if not state.get(field)
        ]
        if missing:
            return {
                "review_status": "abandoned",
                "errors": [f"alert is missing required fields: {', '.join(missing)}"],
            }
        return {
            "review_status": "in_progress",
            "as_of": state.get("as_of") or state["window_end"],
        }

    def plan(self, state: InvestigationState) -> dict[str, Any]:
        """Ask the model which optional tools to add, then filter the answer."""
        prompt = PLAN_INSTRUCTIONS.format(
            system=SYSTEM_RULES,
            case_id=state["case_id"],
            account_id=state["account_id"],
            window_start=state["window_start"],
            window_end=state["window_end"],
            alert_score=state.get("alert_score", 0.0),
            alert_basis=state.get("alert_basis", "unknown"),
            model_name=state.get("model_name", "unknown"),
            available_tools="\n".join(f"- {t}" for t in ALLOWED_TOOLS),
        )
        try:
            proposed = self.llm.propose_plan(prompt)
        except Exception as exc:
            # A planning failure is survivable: the mandatory baseline still runs.
            ordered, rejected = validate_plan([])
            return {
                "plan": ordered,
                "errors": [f"planning failed, using baseline only: {type(exc).__name__}: {exc}"],
            }

        ordered, rejected = validate_plan(proposed.tools)
        update: dict[str, Any] = {"plan": ordered}
        if rejected:
            update["errors"] = [
                f"planner proposed unavailable tools, ignored: {', '.join(rejected)}"
            ]
        return update

    def gather(self, state: InvestigationState) -> dict[str, Any]:
        """Run the planned tools within budget, recording every outcome."""
        budget = state.get("tool_budget", 0)
        already_called = {record["tool"] for record in state.get("tool_calls", [])}
        records, evidence_ids, errors = [], [], []

        for tool in state.get("plan", []):
            if budget <= 0:
                errors.append("tool budget exhausted before the plan completed")
                break
            if tool in already_called:
                continue
            arguments = default_arguments(tool, dict(state))
            if tool == "get_model_explanation" and not arguments:
                continue  # nothing triggered this alert, so nothing to explain
            outcome = self.toolset.call(tool, state["case_id"], **arguments)
            budget -= 1
            records.append(outcome.to_record())
            if outcome.ok and outcome.evidence_id:
                evidence_ids.append(outcome.evidence_id)
            elif outcome.error:
                errors.append(f"{tool}: {outcome.error}")

        return {
            "tool_calls": records,
            "evidence_ids": evidence_ids,
            "tool_budget": budget,
            "gather_rounds_remaining": max(state.get("gather_rounds_remaining", 1) - 1, 0),
            "errors": errors,
        }

    def analyze(self, state: InvestigationState) -> dict[str, Any]:
        """Turn evidence into separable statements, then check the citations."""
        evidence = self._evidence_for(state)
        prompt = ANALYZE_INSTRUCTIONS.format(
            system=SYSTEM_RULES,
            case_id=state["case_id"],
            account_id=state["account_id"],
            window_start=state["window_start"],
            window_end=state["window_end"],
            evidence=_format_evidence(evidence),
        )
        try:
            analysis = self.llm.analyze(prompt)
        except Exception as exc:
            return {"errors": [f"analysis failed: {type(exc).__name__}: {exc}"]}

        known = self._known_evidence_ids(state)
        findings: list[Finding] = []
        errors: list[str] = []
        for item in analysis.findings:
            invented = [eid for eid in item.evidence_ids if eid not in known]
            if invented:
                # A citation to evidence that does not exist is downgraded, not
                # dropped: the observation may still be a legitimate inference,
                # but it is no longer allowed to present itself as a fact.
                errors.append(
                    f"finding cited unknown evidence {', '.join(invented)}; "
                    "downgraded to inference"
                )
                findings.append(
                    Finding(
                        statement=item.statement,
                        evidence_ids=[e for e in item.evidence_ids if e in known],
                        kind="inference",
                    )
                )
                continue
            findings.append(
                Finding(
                    statement=item.statement,
                    evidence_ids=list(item.evidence_ids),
                    kind=item.kind,
                )
            )

        return {
            "findings": findings,
            "alternative_explanations": list(analysis.alternative_explanations),
            "missing_information": list(analysis.missing_information),
            "errors": errors,
        }

    def draft(self, state: InvestigationState) -> dict[str, Any]:
        """Produce a schema-valid report."""
        evidence = self._evidence_for(state)
        prompt = DRAFT_INSTRUCTIONS.format(
            system=SYSTEM_RULES,
            case_id=state["case_id"],
            account_id=state["account_id"],
            window_start=state["window_start"],
            window_end=state["window_end"],
            alert_score=state.get("alert_score", 0.0),
            model_name=state.get("model_name", "unknown"),
            evidence=_format_evidence(evidence),
            findings="\n".join(
                f"- [{f['kind']}] {f['statement']} {f['evidence_ids']}"
                for f in state.get("findings", [])
            )
            or "(none)",
            alternatives="\n".join(f"- {a}" for a in state.get("alternative_explanations", []))
            or "(none)",
            missing="\n".join(f"- {m}" for m in state.get("missing_information", []))
            or "(none)",
        )
        version = state.get("report_version", 0) + 1
        try:
            report = self.llm.draft(prompt)
        except Exception as exc:
            return {
                "errors": [f"drafting failed: {type(exc).__name__}: {exc}"],
                "review_status": "abandoned",
            }

        # Provenance is overwritten, never taken from the model: these four
        # fields identify what was investigated and must match the alert.
        payload = report.model_dump()
        payload.update(
            case_id=state["case_id"],
            account_id=state["account_id"],
            window_start=state["window_start"],
            window_end=state["window_end"],
            report_version=version,
            review_status="awaiting_review",
            evidence_ids=[eid for eid, _tool, _result in evidence],
        )
        return {"draft_report": payload, "report_version": version}

    def verify(self, state: InvestigationState) -> dict[str, Any]:
        """Verify the draft through the three gates.

        Delegates to :func:`aml.reporting.verification.verify_report`, which
        checks citations, then arithmetic, then qualitative support — so a
        fabricated figure is settled deterministically and never reaches a model
        that might rationalise it.
        """
        payload = state.get("draft_report") or {}
        report = verify_report(
            findings=payload.get("findings", []),
            ledger=self.ledger,
            case_id=state["case_id"],
            window_start=datetime.fromisoformat(state["window_start"]),
            window_end=datetime.fromisoformat(state["window_end"]),
            judge=self._judge,
        )
        verdicts = [
            ClaimVerdict(
                claim=claim.claim,
                status=claim.status,
                evidence_ids=claim.evidence_ids,
                reason=claim.reason,
            )
            for claim in report.claims
        ]
        return {
            "claim_verdicts": verdicts,
            "unresolved_claims": report.unresolved_statements,
            "verification": report.to_dict(),
        }

    def _judge(self, claim: str, evidence_results: list[dict]) -> tuple[str, str]:
        """Qualitative support judgement for one claim.

        Any failure resolves to ``unsupported``. A judge that cannot answer has
        not approved anything, and treating an outage as a pass would quietly
        disable the only gate a reader cannot check for themselves.
        """
        prompt = JUDGE_INSTRUCTIONS.format(
            system=SYSTEM_RULES,
            claim=claim,
            evidence=_format_evidence(
                [
                    (f"evidence {index + 1}", "cited", result)
                    for index, result in enumerate(evidence_results)
                ]
            ),
        )
        try:
            judgement = self.llm.judge_claim(prompt)
        except Exception as exc:
            return "unsupported", f"verification failed: {type(exc).__name__}: {exc}"
        status = judgement.status.strip().lower()
        if status not in CLAIM_STATUSES:
            return "unsupported", f"judge returned an unknown status {judgement.status!r}"
        return status, judgement.reason

    def revise(self, state: InvestigationState) -> dict[str, Any]:
        """Downgrade or label what verification could not support.

        Deterministic, not a model call: the point of revision is to make the
        report honest about specific claims, and asking the model to rewrite
        them invites it to restate the same claim more carefully.
        """
        payload = dict(state.get("draft_report") or {})
        unresolved = set(state.get("unresolved_claims", []))
        if not unresolved:
            return {}

        contradicted = {
            v["claim"] for v in state.get("claim_verdicts", []) if v["status"] == "contradicted"
        }
        kept, limitations = [], list(payload.get("limitations", []))
        for finding in payload.get("findings", []):
            if finding["statement"] not in unresolved:
                kept.append(finding)
                continue
            if finding["statement"] in contradicted:
                # Evidence conflicts with it, so it leaves the report entirely
                # and is recorded as a limitation instead.
                limitations.append(
                    f"A statement was removed because the evidence contradicted it: "
                    f"{finding['statement']}"
                )
                continue
            kept.append({**finding, "kind": "hypothesis"})
            limitations.append(
                f"Not established by the available evidence, retained as an "
                f"unresolved hypothesis: {finding['statement']}"
            )

        payload["findings"] = kept
        payload["limitations"] = limitations
        return {
            "draft_report": payload,
            "revisions_remaining": max(state.get("revisions_remaining", 1) - 1, 0),
            "unresolved_claims": [],
        }

    def finalize_for_review(self, state: InvestigationState) -> dict[str, Any]:
        """Hand the report to a human. The graph stops here until resumed."""
        return {"review_status": "awaiting_review"}

    def apply_review(self, state: InvestigationState) -> dict[str, Any]:
        """Record a human decision. Only a human can produce this."""
        decision = state.get("reviewer_decision")
        status = {
            "approve": "approved",
            "reject": "rejected",
            "request_revision": "revision_requested",
        }.get(decision or "", "awaiting_review")
        payload = dict(state.get("draft_report") or {})
        if payload:
            payload["review_status"] = status
        return {
            "review_status": status,
            "draft_report": payload,
            "reviewed_at": datetime.now(UTC).isoformat(),
        }


def report_from_state(state: InvestigationState) -> InvestigationReport:
    """Rebuild a validated report object from stored state."""
    return InvestigationReport.model_validate(state["draft_report"])
