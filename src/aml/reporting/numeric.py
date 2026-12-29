"""Deterministic checking of the numbers a claim asserts.

Plan section 5: *use deterministic tests for numerical claims*. A monetary total
is exactly the kind of statement an 8B model will confidently paraphrase wrong,
and it is also exactly the kind a machine can check — so a model never gets the
final word on arithmetic here.

**This is a necessary condition, not a sufficient one.** Finding 23 somewhere in
the evidence does not make "there were 23 transactions" true; the sentence could
attach the figure to the wrong quantity. So the check can only *fail* a claim.
What it catches is the fabricated figure — a number that appears nowhere in the
evidence the claim cites — which is the failure mode that matters most, because
it is the one a reader cannot detect.

Claims that survive the check go on to qualitative judgement. Claims that do not
are unsupported, and no model opinion overrides that.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

#: Tolerance for comparing a claim's figure with the evidence's. One cent, so
#: reformatting (10133.71 vs 10,133.710) matches but rounding a total to
#: "10,000" does not.
TOLERANCE = 0.005

#: Spans that look numeric but are not quantities the claim asserts: dates,
#: ISO timestamps, and evidence ids. Stripped before extraction, because
#: "2022-09-01" would otherwise read as three figures to verify.
_NON_QUANTITY_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b"),  # dates/timestamps
    re.compile(r"\b[A-Z]+-\d+-E-\d+\b"),  # evidence ids
    re.compile(r"\b[A-Z]+-\d{3,}\b"),  # case ids
    re.compile(r"\b\d{2}:\d{2}(?::\d{2})?\b"),  # bare times
)

#: A number, optionally with thousands separators and a decimal part.
_NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class NumericCheck:
    """The outcome of checking one claim's figures."""

    claim: str
    claimed: list[float] = field(default_factory=list)
    unmatched: list[float] = field(default_factory=list)
    reason: str = ""

    @property
    def has_numbers(self) -> bool:
        return bool(self.claimed)

    @property
    def passed(self) -> bool:
        return not self.unmatched


def extract_claim_numbers(claim: str) -> list[float]:
    """Figures a claim asserts, in order, excluding dates and identifiers."""
    scrubbed = claim
    for pattern in _NON_QUANTITY_PATTERNS:
        scrubbed = pattern.sub(" ", scrubbed)
    numbers = []
    for match in _NUMBER.finditer(scrubbed):
        try:
            numbers.append(float(match.group().replace(",", "")))
        except ValueError:  # pragma: no cover - the pattern guarantees a float
            continue
    return numbers


def collect_evidence_numbers(payload: Any) -> set[float]:
    """Every number anywhere in an evidence result.

    Walks nested structures, and reads numbers out of strings too: an entity
    name like ``Corporation #1301`` carries a figure a claim may legitimately
    cite. Booleans are excluded — in Python ``True`` is ``1``, and letting it
    through would match a claim of "1 transaction" against a ``truncated`` flag.

    **Collection lengths count as numbers.** A claim like "8 different
    currencies" asserts a figure the evidence expresses structurally — eight
    entries in ``by_currency`` — rather than as a value. Without this, the gate
    contradicts a true claim, which it did on the first real run, and the revise
    step then deleted a correct statement from the report. Widening the set
    slightly weakens the gate against a fabricated figure that happens to equal
    some collection's size, which is the right trade: letting a wrong figure
    through to the judge is recoverable, deleting a correct finding is not.
    """
    numbers: set[float] = set()

    def walk(node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, int | float):
            numbers.add(float(node))
        elif isinstance(node, str):
            numbers.update(extract_claim_numbers(node))
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list | tuple | set):
            numbers.add(float(len(node)))
            for value in node:
                walk(value)

    walk(payload)
    return numbers


def _matches(value: float, available: set[float]) -> bool:
    return any(abs(value - candidate) <= TOLERANCE for candidate in available)


def _format(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".") if value % 1 else f"{value:,.0f}"


def check_numbers_against_evidence(
    claim: str, evidence_results: list[dict]
) -> NumericCheck:
    """Check every figure in ``claim`` against the evidence it cites."""
    claimed = extract_claim_numbers(claim)
    if not claimed:
        return NumericCheck(claim=claim, reason="the claim asserts no figures")

    available: set[float] = set()
    for result in evidence_results:
        available |= collect_evidence_numbers(result)

    unmatched = [value for value in claimed if not _matches(value, available)]
    if not unmatched:
        return NumericCheck(
            claim=claim,
            claimed=claimed,
            reason=(
                f"every figure in the claim ({', '.join(_format(v) for v in claimed)}) "
                "appears in the cited evidence"
            ),
        )
    return NumericCheck(
        claim=claim,
        claimed=claimed,
        unmatched=unmatched,
        reason=(
            "the cited evidence contains no such figure as "
            + ", ".join(_format(v) for v in unmatched)
        ),
    )
