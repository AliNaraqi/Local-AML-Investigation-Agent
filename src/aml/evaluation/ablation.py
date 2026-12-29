"""Ablation configurations from plan section 5.5.

Each rung removes one capability so its contribution is visible. The question
each answers is recorded with it, because an ablation table without the
questions is a list of numbers nobody can interpret.

The report-only rungs hold the *case set fixed* (plan 5.5): they all investigate
the same alerted account-windows, so differences are attributable to the
investigation rather than to which cases detection surfaced. The rung that
changes detection is marked as such, and its results are not comparable with the
others on report quality alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AblationConfig:
    """One rung of the ablation."""

    key: str
    label: str
    question: str
    detection: str
    generation: str
    retrieval: str
    verification: str

    @property
    def changes_detection(self) -> bool:
        """Whether this rung changes which cases exist.

        When true, its report metrics are computed over a *different* case set
        and must not be placed beside the others as if they were not.
        """
        return self.detection != "ml"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "changes_detection": self.changes_detection}


ABLATIONS: tuple[AblationConfig, ...] = (
    AblationConfig(
        key="rule_template",
        label="Rule-based detection + template report",
        question="What is the non-ML baseline?",
        detection="rules",
        generation="template",
        retrieval="fixed",
        verification="none",
    ),
    AblationConfig(
        key="ml_template",
        label="ML detection + template report",
        question="What does predictive ML add over rules?",
        detection="ml",
        generation="template",
        retrieval="fixed",
        verification="none",
    ),
    AblationConfig(
        key="ml_llm_fixed",
        label="ML detection + local LLM with fixed evidence",
        question="What does generation add over a template?",
        detection="ml",
        generation="llm",
        retrieval="fixed",
        verification="none",
    ),
    AblationConfig(
        key="ml_agent",
        label="ML detection + LangGraph + MCP",
        question="Does agentic retrieval improve completeness?",
        detection="ml",
        generation="llm",
        retrieval="agentic",
        verification="none",
    ),
    AblationConfig(
        key="full",
        label="Full system + independent claim verification",
        question="Does verification reduce unsupported claims?",
        detection="ml",
        generation="llm",
        retrieval="agentic",
        verification="three_gate",
    ),
)

ABLATION_KEYS = tuple(config.key for config in ABLATIONS)


def get_ablation(key: str) -> AblationConfig:
    for config in ABLATIONS:
        if config.key == key:
            return config
    raise ValueError(
        f"unknown ablation {key!r}; known: {', '.join(ABLATION_KEYS)}"
    )


def report_only_ablations() -> tuple[AblationConfig, ...]:
    """Rungs that share one case set, so report metrics are comparable."""
    return tuple(config for config in ABLATIONS if not config.changes_detection)


def comparability_note(configs: tuple[AblationConfig, ...]) -> str:
    """How a table of these rungs may and may not be read."""
    changing = [c.key for c in configs if c.changes_detection]
    if not changing:
        return (
            "All rungs share one fixed case set, so differences in report "
            "metrics are attributable to the investigation pipeline."
        )
    return (
        "Rung(s) "
        + ", ".join(changing)
        + " change detection and therefore investigate a different case set. "
        "Their report metrics are not comparable with the others; compare "
        "end-to-end detection plus investigation separately."
    )
