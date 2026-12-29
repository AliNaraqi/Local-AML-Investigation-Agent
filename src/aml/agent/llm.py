"""The language model, behind a narrow interface.

The graph never holds a chat object. It calls four typed methods, each of which
returns a validated Pydantic object — so a malformed or evasive response is a
caught validation error at the boundary rather than a malformed report three
nodes later.

Two implementations: :class:`OllamaLLM` against a local model, and
:class:`ScriptedLLM` for tests. Scripted is not a mock of the interface — it
satisfies the same contract, so the graph tests exercise real node logic with
deterministic text instead of asserting against a 15-second model call.
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from aml.reporting.schema import InvestigationReport, ReportFinding

#: Deterministic by default. An investigation that produces a different report
#: from the same evidence on a second run cannot be evaluated.
DEFAULT_TEMPERATURE = 0.0

#: The local model the project is built against. Tool-capable and already
#: present, which is why it is preferred over downloading another 8B model.
DEFAULT_MODEL = "llama3.1:8b"


class ProposedPlan(BaseModel):
    """Which optional tools to call, and why."""

    tools: list[str] = Field(default_factory=list)
    rationale: str = ""


class AnalysisResult(BaseModel):
    """What the evidence shows, as separable statements."""

    findings: list[ReportFinding] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ClaimJudgement(BaseModel):
    """Whether cited evidence substantiates one claim."""

    status: str = Field(
        description="supported, partially_supported, unsupported, or contradicted"
    )
    reason: str = ""


class InvestigationLLM(Protocol):
    """What the graph asks a model to do."""

    def propose_plan(self, context: str) -> ProposedPlan: ...
    def analyze(self, context: str) -> AnalysisResult: ...
    def draft(self, context: str) -> InvestigationReport: ...
    def judge_claim(self, context: str) -> ClaimJudgement: ...


class OllamaLLM:
    """A local Ollama model, constrained to structured output."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        num_ctx: int = 8192,
        num_predict: int = 1024,
    ):
        from langchain_ollama import ChatOllama

        self.model = model
        self._chat = ChatOllama(
            model=model,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )

    def _structured(self, schema: type[BaseModel], context: str) -> Any:
        return self._chat.with_structured_output(schema).invoke(context)

    def propose_plan(self, context: str) -> ProposedPlan:
        return self._structured(ProposedPlan, context)

    def analyze(self, context: str) -> AnalysisResult:
        return self._structured(AnalysisResult, context)

    def draft(self, context: str) -> InvestigationReport:
        return self._structured(InvestigationReport, context)

    def judge_claim(self, context: str) -> ClaimJudgement:
        return self._structured(ClaimJudgement, context)


class ScriptedLLM:
    """A deterministic stand-in satisfying the same contract.

    Used by the graph tests. Each method returns the queued response for that
    method, or a sensible default, and records the context it was given so a
    test can assert what the model was actually shown.
    """

    def __init__(
        self,
        plans: list[ProposedPlan] | None = None,
        analyses: list[AnalysisResult] | None = None,
        drafts: list[InvestigationReport] | None = None,
        judgements: list[ClaimJudgement] | None = None,
    ):
        self._plans = list(plans or [])
        self._analyses = list(analyses or [])
        self._drafts = list(drafts or [])
        self._judgements = list(judgements or [])
        self.contexts: dict[str, list[str]] = {
            "propose_plan": [],
            "analyze": [],
            "draft": [],
            "judge_claim": [],
        }

    def _next(self, queue: list, default):
        return queue.pop(0) if queue else default

    def propose_plan(self, context: str) -> ProposedPlan:
        self.contexts["propose_plan"].append(context)
        return self._next(self._plans, ProposedPlan())

    def analyze(self, context: str) -> AnalysisResult:
        self.contexts["analyze"].append(context)
        return self._next(self._analyses, AnalysisResult())

    def draft(self, context: str) -> InvestigationReport:
        self.contexts["draft"].append(context)
        if self._drafts:
            return self._drafts.pop(0)
        raise AssertionError("ScriptedLLM was asked to draft with no queued report")

    def judge_claim(self, context: str) -> ClaimJudgement:
        self.contexts["judge_claim"].append(context)
        return self._next(self._judgements, ClaimJudgement(status="supported"))
