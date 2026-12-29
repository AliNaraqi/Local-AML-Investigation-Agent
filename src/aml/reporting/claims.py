"""Splitting a report statement into independently verifiable claims.

Plan section 5: *split each material factual statement into independently
verifiable claims*. The reason is in the ESCR definition — a report that bundles
four assertions into one sentence gets one verdict for four claims, and an agent
can raise its score simply by writing longer sentences.

**This splitter is deliberately conservative and deliberately not a model.**
It divides on structural boundaries only: sentence ends, semicolons, and
coordinating conjunctions that join two clauses each carrying their own subject
and verb. It does not attempt semantic decomposition, so
"23 transactions totalling USD 10,133.71" stays one claim with two figures
rather than becoming two claims.

That under-splits rather than over-splits, which is the safer direction: a
compound claim verified as a whole fails if any part of it fails, whereas a bad
split can detach a figure from the quantity it describes and verify nonsense.
Figure-level granularity is recovered separately by
:mod:`aml.reporting.numeric`, which checks each number in a claim individually.
"""

from __future__ import annotations

import re

#: Conjunctions that may join two independent clauses.
_CONJUNCTIONS = ("and", "but", "while", "whereas")

#: A clause needs a subject-ish opener to be independent. Splitting on every
#: "and" would turn "16 were sent and 7 received" — one quantity pair — into two
#: fragments, one of which has no verb and cannot be verified at all.
_INDEPENDENT_OPENER = re.compile(
    r"^(?:the|this|that|these|those|it|they|he|she|there|its|their|his|her|an?|"
    r"account|holder|transactions?|counterpart(?:y|ies))\b",
    re.IGNORECASE,
)

#: A clause also needs a verb to stand alone.
_HAS_VERB = re.compile(
    r"\b(?:is|was|are|were|has|have|had|made|sent|received|reached|shows?|"
    r"showed|appears?|appeared|totall?ed|totals?|remains?|remained|involved|"
    r"involves?|holds?|held|opened|operates?|operated|began|ranged|count(?:s|ed)?)\b",
    re.IGNORECASE,
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _is_independent(fragment: str) -> bool:
    text = fragment.strip()
    return bool(text) and bool(_INDEPENDENT_OPENER.match(text)) and bool(_HAS_VERB.search(text))


def _split_on_conjunctions(sentence: str) -> list[str]:
    """Divide a sentence where a conjunction joins two independent clauses."""
    pattern = re.compile(
        r"(?:,\s*|;\s*|\s+)(?:" + "|".join(_CONJUNCTIONS) + r")\s+", re.IGNORECASE
    )
    parts, cursor = [], 0
    for match in pattern.finditer(sentence):
        left = sentence[cursor : match.start()]
        right = sentence[match.end() :]
        # Both sides must stand alone, or this conjunction is joining phrases
        # inside one clause rather than two clauses.
        if _is_independent(left) and _is_independent(right):
            parts.append(left)
            cursor = match.end()
    parts.append(sentence[cursor:])
    return [p for p in parts if p.strip()]


def _normalise(fragment: str) -> str:
    text = " ".join(fragment.split()).strip(" ,;")
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def split_into_atomic_claims(statement: str) -> list[str]:
    """Split one statement into independently verifiable claims."""
    if not statement or not statement.strip():
        return []

    claims: list[str] = []
    for sentence in _SENTENCE_END.split(statement.strip()):
        if not sentence.strip():
            continue
        for chunk in re.split(r";\s*", sentence):
            if not chunk.strip():
                continue
            claims.extend(_split_on_conjunctions(chunk))

    normalised = [_normalise(claim) for claim in claims]
    return [claim for claim in normalised if claim]
