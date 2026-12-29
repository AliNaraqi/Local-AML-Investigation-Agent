"""Non-ML baselines: a rule detector and a template report writer.

The bottom two rungs of the ablation (plan 5.5). Both exist to answer "what did
the ML and the LLM actually add?", so both are deliberately plain.

**The rules are the kind a compliance team would actually write** — a large
transfer, cash just under a reporting threshold, a cross-currency wire — and
each carries its rationale, because a rule baseline nobody can read is not a
baseline.

**The template cannot hallucinate.** Every figure it states is copied from a
deterministic tool result and cited to it, and it makes no inference and offers
no alternative explanation. That is precisely what the LLM rungs are measured
against: whatever they add over this is what generation bought.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

#: A common cash-reporting threshold. Amounts sitting just below a round
#: reporting limit are the classic structuring signature.
REPORTING_THRESHOLD = 10_000.0

#: How close to the threshold counts as "just under".
_STRUCTURING_BAND = 0.1


@dataclass(frozen=True)
class Rule:
    """One hand-written detection rule."""

    name: str
    rationale: str
    weight: float
    expression: pl.Expr


RULES: tuple[Rule, ...] = (
    Rule(
        name="large_amount",
        rationale=(
            "A single transfer far above typical retail activity is the oldest "
            "manual review trigger there is."
        ),
        weight=0.5,
        expression=pl.col("amount_paid") >= 1_000_000.0,
    ),
    Rule(
        name="structuring_below_threshold",
        rationale=(
            "Cash just under a reporting threshold is the classic structuring "
            "signature: the amount is chosen to avoid a filing, not by the trade."
        ),
        weight=0.4,
        expression=(pl.col("payment_format") == "Cash")
        & (pl.col("amount_paid") >= REPORTING_THRESHOLD * (1 - _STRUCTURING_BAND))
        & (pl.col("amount_paid") < REPORTING_THRESHOLD),
    ),
    Rule(
        name="cross_currency_wire",
        rationale=(
            "A wire that changes currency crosses both a border and a book, which "
            "is where tracing gets hard."
        ),
        weight=0.3,
        expression=(pl.col("payment_format") == "Wire") & pl.col("is_cross_currency"),
    ),
    Rule(
        name="high_value_cash",
        rationale=(
            "Cash above the reporting threshold is reportable on its own terms and "
            "belongs in any baseline."
        ),
        weight=0.4,
        expression=(pl.col("payment_format") == "Cash")
        & (pl.col("amount_paid") >= REPORTING_THRESHOLD),
    ),
)


class RuleDetector:
    """Hand-written rules, scored additively and capped at 1.0."""

    def __init__(self, rules: tuple[Rule, ...] = RULES):
        self.rules = rules

    def score(self, transactions: pl.DataFrame) -> pl.DataFrame:
        """Add ``rule_score`` and ``rule_hits`` to each transaction."""
        if transactions.height == 0:
            return transactions.with_columns(
                rule_score=pl.lit(0.0, dtype=pl.Float64),
                rule_hits=pl.lit([], dtype=pl.List(pl.String)),
            )

        flags = transactions.with_columns(
            **{f"_hit_{rule.name}": rule.expression.fill_null(False) for rule in self.rules}  # noqa: FBT003
        )
        score = pl.sum_horizontal(
            [
                pl.when(pl.col(f"_hit_{rule.name}")).then(rule.weight).otherwise(0.0)
                for rule in self.rules
            ]
        ).clip(0.0, 1.0)
        hits = pl.concat_list(
            [
                pl.when(pl.col(f"_hit_{rule.name}"))
                .then(pl.lit(rule.name))
                .otherwise(None)
                for rule in self.rules
            ]
        ).list.drop_nulls()

        return flags.with_columns(rule_score=score, rule_hits=hits).drop(
            [f"_hit_{rule.name}" for rule in self.rules]
        )

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": rule.name, "weight": rule.weight, "rationale": rule.rationale}
            for rule in self.rules
        ]


#: Stated on every template report. The dataset lacks these outright.
_TEMPLATE_LIMITATIONS = (
    "This dataset contains no KYC status, beneficial ownership, account opening "
    "date, customer risk rating, stated transaction purpose or source of funds. "
    "None of these can be inferred from transaction records.",
    "Amounts are reported per currency. The dataset mixes multiple currencies "
    "with no conversion table, so no combined total is defined.",
    "This report was produced from a fixed template and contains no analysis "
    "beyond the figures retrieved. It offers no assessment of whether the "
    "activity is unusual.",
)


def render_template_report(
    case_id: str,
    account_id: str,
    window_start: str,
    window_end: str,
    alert_score: float,
    summary: dict[str, Any],
    summary_evidence_id: str,
) -> dict[str, Any]:
    """Build a report dict from a verified transaction summary, nothing else.

    Every statement is a direct restatement of a figure in ``summary``, cited to
    the evidence id that produced it. No inference, no hypothesis, no
    alternative explanation — those are what the LLM rungs add.
    """
    count = int(summary.get("transaction_count", 0) or 0)
    sent = int(summary.get("sent_count", 0) or 0)
    received = int(summary.get("received_count", 0) or 0)
    self_transfers = int(summary.get("self_transfer_count", 0) or 0)

    # The side counts overlap wherever the account is both sender and receiver.
    # Stating the total without the overlap reads as arithmetically wrong, which
    # is how a correct report loses a reader's trust.
    side_counts = f"{sent} sent and {received} received"
    if self_transfers:
        side_counts += (
            f", of which {self_transfers} had this account on both sides and are "
            "counted once in the total"
        )
    findings = [
        {
            "statement": (
                f"The account was party to {count} transactions during the "
                f"investigation window: {side_counts}."
            ),
            "kind": "fact",
            "evidence_ids": [summary_evidence_id],
        }
    ]
    for entry in summary.get("by_currency", []):
        findings.append(
            {
                "statement": (
                    f"In {entry['currency']}, the account was party to "
                    f"{int(entry['transaction_count'])} transactions totalling "
                    f"{entry['total_amount']:,.2f}."
                ),
                "kind": "fact",
                "evidence_ids": [summary_evidence_id],
            }
        )

    return {
        "case_id": case_id,
        "account_id": account_id,
        "window_start": window_start,
        "window_end": window_end,
        "executive_summary": (
            f"Account {account_id} was flagged with a score of {alert_score:.6f} and "
            f"was party to {count} transactions in the investigation window. This "
            "report restates the retrieved figures and makes no assessment."
        ),
        "reason_for_alert": (
            f"The detection stage scored this account-window at {alert_score:.6f}, "
            "above the alerting threshold selected on validation data."
        ),
        "account_information": "",
        "activity_analysis": "",
        "counterparty_assessment": "",
        "model_explanation": "",
        "findings": findings,
        "alternative_explanations": [],
        "limitations": list(_TEMPLATE_LIMITATIONS),
        "recommended_next_steps": [
            "A human analyst should review the transaction records directly.",
        ],
        "evidence_ids": [summary_evidence_id],
        "report_version": 1,
        "review_status": "awaiting_review",
    }
