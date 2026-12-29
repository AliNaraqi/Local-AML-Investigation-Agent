"""Versioned local investigation guidance, retrievable as evidence.

These are this project's own working rules for how an AML analyst should read
the available data. They are **not** regulatory guidance and carry no legal
weight; they exist so the agent's methodology is itself citable and versioned
rather than improvised per case.
"""

from __future__ import annotations

from dataclasses import dataclass

POLICY_VERSION = "2026.12-local-1"


@dataclass(frozen=True)
class Policy:
    """One retrievable guidance note."""

    topic: str
    title: str
    version: str
    body: str


_POLICIES: tuple[Policy, ...] = (
    Policy(
        topic="alert_handling",
        title="What an alert is and is not",
        version=POLICY_VERSION,
        body=(
            "A model alert is a prioritisation signal, not a finding. It means the "
            "account's activity resembles patterns labelled as laundering in a "
            "synthetic training set. It is not evidence of criminal intent, of a "
            "predicate offence, or of wrongdoing by the account holder. Never "
            "describe an alerted account as having laundered money; describe what "
            "the records show and what would be needed to establish more."
        ),
    ),
    Policy(
        topic="evidence_citation",
        title="Citing evidence",
        version=POLICY_VERSION,
        body=(
            "Every factual statement about account activity must cite the evidence "
            "id it came from. Monetary totals and transaction counts come from "
            "get_transaction_summary, never from arithmetic performed while "
            "writing. If a figure is not in a tool result, it is not a fact and "
            "must not appear as one."
        ),
    ),
    Policy(
        topic="currency",
        title="Multiple currencies",
        version=POLICY_VERSION,
        body=(
            "This dataset records 15 currencies and ships no conversion table. "
            "Report totals per currency. Never add amounts across currencies, and "
            "never convert them — any converted figure would be invented. A "
            "transaction whose paid and received currencies differ is a genuine "
            "cross-currency transfer, not a data error."
        ),
    ),
    Policy(
        topic="missing_information",
        title="Information this dataset does not contain",
        version=POLICY_VERSION,
        body=(
            "There is no KYC data, no beneficial ownership, no account opening "
            "date, no customer risk rating, no stated transaction purpose and no "
            "occupation or business description. Their absence must be stated in "
            "the limitations section rather than filled in by inference. An "
            "entity name such as 'Corporation #33520' is a synthetic label and "
            "says nothing about a real business."
        ),
    ),
    Policy(
        topic="behavioural_baselines",
        title="Reading behavioural change",
        version=POLICY_VERSION,
        body=(
            "The small releases span roughly 18 days, and many accounts appear "
            "for the first time inside the investigation window. Where "
            "analyze_behavior reports comparable=false there is no baseline, and "
            "no statement about a change in behaviour can be supported. Do not "
            "characterise a first observed transaction as unusual activity."
        ),
    ),
    Policy(
        topic="network_coverage",
        title="Reading a bounded network",
        version=POLICY_VERSION,
        body=(
            "get_account_network returns a subgraph bounded by hops, node count "
            "and the case window. A counterparty's absence from it is not "
            "evidence the relationship does not exist. Where truncated=true, say "
            "the neighbourhood was capped and give the bounds."
        ),
    ),
    Policy(
        topic="escalation",
        title="Decisions the agent may not take",
        version=POLICY_VERSION,
        body=(
            "The agent drafts; a human decides. It must not approve a case, file "
            "or recommend filing a regulatory report, restrict or freeze an "
            "account, contact a customer, or assert criminal intent. Its "
            "recommendation is a proposed next investigative step for a human "
            "reviewer to accept or reject."
        ),
    ),
)

POLICY_TOPICS: tuple[str, ...] = tuple(p.topic for p in _POLICIES)


def get_policy(topic: str) -> Policy:
    """Retrieve one guidance note by topic."""
    for policy in _POLICIES:
        if policy.topic == topic:
            return policy
    raise KeyError(f"unknown policy topic {topic!r}; known topics: {', '.join(POLICY_TOPICS)}")


def all_policies() -> tuple[Policy, ...]:
    return _POLICIES
