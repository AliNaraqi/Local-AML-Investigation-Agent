"""Human claim annotation, and validating the automated judge against it.

Plan section 5.3: *validate automated claim judges against human annotations;
report agreement and category-level errors*. Without this, the qualitative half
of every ESCR figure is the writer model grading its own homework — and the
project's own limitation list puts that first.

**The sheet does not show the judge's verdict.** This is the single property the
whole measurement rests on. An annotator who can see that the model said
"supported" will agree with it more often, and the resulting agreement figure
would measure anchoring rather than correctness. The sheet shows the claim and
the evidence; the verdict is rejoined afterwards by key.

Agreement is reported as raw agreement *and* Cohen's kappa. Raw agreement
flatters a judge that always predicts the majority label: with 90% of claims
genuinely supported, a judge that says "supported" to everything scores 0.9 and
has learned nothing. Kappa discounts that to zero.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

#: Columns the sheet presents to an annotator. Deliberately minimal: a claim,
#: what it cites, the evidence itself, and two columns to fill in.
ANNOTATION_COLUMNS = (
    "claim_key",
    "case_id",
    "claim",
    "evidence_ids",
    "evidence",
    "human_status",
    "human_note",
)

#: The statuses an annotator may record — the same four the judge uses.
VALID_STATUSES = ("supported", "partially_supported", "unsupported", "contradicted")

#: Ranked from most to least supportive, so a disagreement's *direction* can be
#: named: a judge above the human is lenient, below is harsh.
_SEVERITY = {
    "supported": 3,
    "partially_supported": 2,
    "unsupported": 1,
    "contradicted": 0,
}

#: Below this many compared claims, no kappa is reported. A coefficient from a
#: handful of claims is noise with a decimal point.
MINIMUM_FOR_KAPPA = 10

#: Evidence is truncated in the sheet so a row stays readable in a spreadsheet.
_EVIDENCE_CHARS = 2_000


class AnnotationError(RuntimeError):
    """A sheet that cannot be used as annotations."""


def _render_evidence(evidence_ids: list[str], ledger, case_id: str) -> str:
    """The evidence behind one claim, as an annotator needs to see it."""
    blocks = []
    for evidence_id in evidence_ids:
        try:
            record = ledger.get(evidence_id)
        except (KeyError, PermissionError):
            blocks.append(f"[{evidence_id}] NOT FOUND in the evidence ledger")
            continue
        if record.case_id != case_id:
            blocks.append(f"[{evidence_id}] belongs to case {record.case_id}, NOT FOUND here")
            continue
        if record.is_error:
            blocks.append(f"[{evidence_id}] ({record.tool}) FAILED: {record.error}")
            continue
        body = json.dumps(record.result, indent=2, default=str)
        if len(body) > _EVIDENCE_CHARS:
            body = body[:_EVIDENCE_CHARS] + "\n...[truncated]"
        blocks.append(f"[{evidence_id}] ({record.tool})\n{body}")
    return "\n\n".join(blocks) if blocks else "(the claim cites no evidence)"


def build_annotation_sheet(case_records: list[dict[str, Any]], ledger) -> pl.DataFrame:
    """One annotatable row per claim, with the evidence and no verdict."""
    rows = []
    for record in case_records:
        case_id = record.get("case_id", "unknown")
        claims = (record.get("verification") or {}).get("claims", [])
        for index, claim in enumerate(claims):
            evidence_ids = list(claim.get("evidence_ids", []))
            rows.append(
                {
                    "claim_key": f"{case_id}::{index}",
                    "case_id": case_id,
                    "claim": claim.get("claim", ""),
                    "evidence_ids": ", ".join(evidence_ids),
                    "evidence": _render_evidence(evidence_ids, ledger, case_id),
                    "human_status": "",
                    "human_note": "",
                }
            )
    if not rows:
        return pl.DataFrame({name: [] for name in ANNOTATION_COLUMNS})
    return pl.DataFrame(rows).select(ANNOTATION_COLUMNS)


def load_annotations(path: Path) -> pl.DataFrame:
    """Read a completed sheet, keeping only annotated rows."""
    frame = pl.read_csv(Path(path), infer_schema_length=0)
    missing = [c for c in ("claim_key", "human_status") if c not in frame.columns]
    if missing:
        raise AnnotationError(
            f"the sheet is missing required column(s): {', '.join(missing)}"
        )

    frame = frame.with_columns(
        human_status=pl.col("human_status").fill_null("").str.strip_chars().str.to_lowercase()
    )
    annotated = frame.filter(pl.col("human_status") != "")

    invalid = annotated.filter(~pl.col("human_status").is_in(list(VALID_STATUSES)))
    if invalid.height:
        offenders = ", ".join(
            f"{row['claim_key']}={row['human_status']!r}" for row in invalid.to_dicts()[:5]
        )
        raise AnnotationError(
            f"invalid human_status value(s): {offenders}. "
            f"Use one of: {', '.join(VALID_STATUSES)}"
        )
    return annotated


@dataclass(frozen=True)
class AgreementReport:
    """How closely the automated judge tracks human annotation."""

    compared: int
    raw_agreement: float | None
    cohens_kappa: float | None
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    optimistic_count: int = 0
    pessimistic_count: int = 0
    unmatched_annotations: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "compared": self.compared,
            "raw_agreement": self.raw_agreement,
            "cohens_kappa": self.cohens_kappa,
            "confusion": {f"{h} -> {j}": n for (h, j), n in self.confusion.items()},
            "optimistic_count": self.optimistic_count,
            "pessimistic_count": self.pessimistic_count,
            "unmatched_annotations": self.unmatched_annotations,
            "caveat": self.caveat,
        }


def _kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa over (human, judge) label pairs."""
    n = len(pairs)
    observed = sum(1 for human, judge in pairs if human == judge) / n
    human_counts = Counter(human for human, _ in pairs)
    judge_counts = Counter(judge for _, judge in pairs)
    expected = sum(
        (human_counts[label] / n) * (judge_counts[label] / n)
        for label in set(human_counts) | set(judge_counts)
    )
    if expected >= 1.0:
        # Both raters used exactly one label: agreement is total but carries no
        # information, so kappa is undefined. Reporting 1.0 would be a lie.
        return 0.0
    return (observed - expected) / (1.0 - expected)


def score_judge_against_humans(
    annotations: pl.DataFrame,
    judge_claims: list[dict[str, Any]],
    minimum: int = MINIMUM_FOR_KAPPA,
) -> AgreementReport:
    """Compare human annotations with the judge's verdicts, by claim key."""
    judge_by_key = {
        claim["claim_key"]: str(claim.get("status", "")).strip().lower()
        for claim in judge_claims
        if claim.get("claim_key")
    }

    pairs: list[tuple[str, str]] = []
    unmatched: list[str] = []
    for row in annotations.to_dicts():
        key = row["claim_key"]
        if key not in judge_by_key:
            unmatched.append(key)
            continue
        pairs.append((row["human_status"], judge_by_key[key]))

    if not pairs:
        return AgreementReport(
            compared=0,
            raw_agreement=None,
            cohens_kappa=None,
            unmatched_annotations=unmatched,
            caveat="no annotated claim matched a judged claim",
        )

    confusion = Counter(pairs)
    optimistic = sum(
        count
        for (human, judge), count in confusion.items()
        if _SEVERITY.get(judge, 0) > _SEVERITY.get(human, 0)
    )
    pessimistic = sum(
        count
        for (human, judge), count in confusion.items()
        if _SEVERITY.get(judge, 0) < _SEVERITY.get(human, 0)
    )

    enough = len(pairs) >= minimum
    return AgreementReport(
        compared=len(pairs),
        raw_agreement=sum(1 for h, j in pairs if h == j) / len(pairs),
        cohens_kappa=_kappa(pairs) if enough else None,
        confusion=dict(confusion),
        optimistic_count=optimistic,
        pessimistic_count=pessimistic,
        unmatched_annotations=unmatched,
        caveat=(
            ""
            if enough
            else f"only {len(pairs)} claims compared; at least {minimum} are needed "
            "before a kappa means anything"
        ),
    )
