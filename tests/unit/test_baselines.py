"""The non-ML baselines: a rule detector and a template report writer."""

from datetime import datetime

import polars as pl

from aml.evaluation.baselines import (
    RULES,
    RuleDetector,
    render_template_report,
)


def _transactions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "transaction_id": [f"T{i}" for i in range(6)],
            "timestamp": [datetime(2022, 9, 8, i) for i in range(6)],
            "from_account_id": ["A", "A", "B", "C", "D", "E"],
            "to_account_id": ["B", "C", "A", "D", "E", "F"],
            "amount_paid": [9_000.0, 1_200_000.0, 50.0, 9_500.0, 300.0, 40.0],
            "payment_currency": ["US Dollar"] * 6,
            "payment_format": ["Cash", "Wire", "Cheque", "Cash", "ACH", "Cheque"],
            "is_cross_currency": [False, True, False, False, False, False],
            "is_self_transfer": [False] * 6,
        }
    )


# --- the rule detector ------------------------------------------------------


def test_every_rule_states_what_it_looks_for():
    """A rule baseline nobody can read is not a baseline."""
    for rule in RULES:
        assert rule.name
        assert len(rule.rationale) > 25


def test_a_large_wire_transfer_is_flagged():
    scored = RuleDetector().score(_transactions())
    assert scored.filter(pl.col("transaction_id") == "T1")["rule_score"][0] > 0


def test_an_ordinary_small_payment_is_not_flagged():
    scored = RuleDetector().score(_transactions())
    assert scored.filter(pl.col("transaction_id") == "T5")["rule_score"][0] == 0.0


def test_structuring_just_under_a_round_threshold_is_flagged():
    """Cash at 9,000 and 9,500 against a 10,000 reporting threshold."""
    scored = RuleDetector().score(_transactions())
    flagged = set(scored.filter(pl.col("rule_score") > 0)["transaction_id"])
    assert "T0" in flagged
    assert "T3" in flagged


def test_scores_are_bounded_to_zero_one():
    scored = RuleDetector().score(_transactions())
    assert scored["rule_score"].min() >= 0.0
    assert scored["rule_score"].max() <= 1.0


def test_the_rules_that_fired_are_recorded_per_transaction():
    """So a template report can say *why*, which is the whole point."""
    scored = RuleDetector().score(_transactions())
    row = scored.filter(pl.col("transaction_id") == "T1").to_dicts()[0]
    assert row["rule_hits"]
    assert any("amount" in hit for hit in row["rule_hits"])


def test_the_detector_is_deterministic():
    first = RuleDetector().score(_transactions())
    second = RuleDetector().score(_transactions())
    assert first.equals(second)


def test_an_empty_frame_scores_without_error():
    empty = _transactions().head(0)
    assert RuleDetector().score(empty).height == 0


# --- the template report ----------------------------------------------------


_SUMMARY = {
    "transaction_count": 23,
    "sent_count": 16,
    "received_count": 7,
    "by_currency": [
        {"currency": "US Dollar", "total_amount": 10133.71, "transaction_count": 23}
    ],
    "transaction_ids": ["T1", "T2"],
}


def test_the_template_report_is_schema_valid():
    from aml.reporting.schema import InvestigationReport

    report = render_template_report(
        case_id="CASE-001",
        account_id="A1",
        window_start="2022-09-08T00:00:00",
        window_end="2022-09-15T00:00:00",
        alert_score=0.91,
        summary=_SUMMARY,
        summary_evidence_id="CASE-001-E-002",
    )
    assert InvestigationReport.model_validate(report)


def test_every_template_figure_comes_from_the_summary():
    """A template cannot hallucinate, and the test pins that it does not try."""
    report = render_template_report(
        case_id="CASE-001",
        account_id="A1",
        window_start="2022-09-08T00:00:00",
        window_end="2022-09-15T00:00:00",
        alert_score=0.91,
        summary=_SUMMARY,
        summary_evidence_id="CASE-001-E-002",
    )
    facts = [f for f in report["findings"] if f["kind"] == "fact"]
    assert facts
    joined = " ".join(f["statement"] for f in facts)
    assert "23" in joined
    assert "10,133.71" in joined or "10133.71" in joined
    for fact in facts:
        assert fact["evidence_ids"] == ["CASE-001-E-002"]


def test_the_template_states_amounts_per_currency():
    summary = {
        **_SUMMARY,
        "by_currency": [
            {"currency": "US Dollar", "total_amount": 100.0, "transaction_count": 1},
            {"currency": "Euro", "total_amount": 200.0, "transaction_count": 1},
        ],
    }
    report = render_template_report(
        case_id="C",
        account_id="A",
        window_start="s",
        window_end="e",
        alert_score=0.5,
        summary=summary,
        summary_evidence_id="E",
    )
    joined = " ".join(f["statement"] for f in report["findings"])
    assert "US Dollar" in joined and "Euro" in joined
    assert "300" not in joined  # never summed across currencies


def test_the_template_carries_the_standing_limitations():
    report = render_template_report(
        case_id="C",
        account_id="A",
        window_start="s",
        window_end="e",
        alert_score=0.5,
        summary=_SUMMARY,
        summary_evidence_id="E",
    )
    joined = " ".join(report["limitations"]).lower()
    assert "kyc" in joined
    assert "beneficial ownership" in joined


def test_the_template_makes_no_inference_or_hypothesis():
    """That is exactly what the LLM rungs are meant to add over it."""
    report = render_template_report(
        case_id="C",
        account_id="A",
        window_start="s",
        window_end="e",
        alert_score=0.5,
        summary=_SUMMARY,
        summary_evidence_id="E",
    )
    assert all(f["kind"] == "fact" for f in report["findings"])
    assert report["alternative_explanations"] == []


def test_a_summary_with_no_transactions_still_produces_a_valid_report():
    from aml.reporting.schema import InvestigationReport

    empty = {
        "transaction_count": 0,
        "sent_count": 0,
        "received_count": 0,
        "by_currency": [],
        "transaction_ids": [],
    }
    report = render_template_report(
        case_id="C",
        account_id="A",
        window_start="s",
        window_end="e",
        alert_score=0.5,
        summary=empty,
        summary_evidence_id="E",
    )
    assert InvestigationReport.model_validate(report)


def test_the_template_explains_overlapping_side_counts():
    """A real case read "36 transactions: 29 sent and 21 received" — correct, but
    29+21=50 and a reader concludes the report is broken.
    """
    report = render_template_report(
        case_id="C",
        account_id="A",
        window_start="s",
        window_end="e",
        alert_score=0.5,
        summary={
            "transaction_count": 36,
            "sent_count": 29,
            "received_count": 21,
            "self_transfer_count": 14,
            "by_currency": [],
            "transaction_ids": [],
        },
        summary_evidence_id="E",
    )
    statement = report["findings"][0]["statement"]
    assert "36" in statement and "29" in statement and "21" in statement
    assert "14" in statement
    assert "both sides" in statement


def test_no_overlap_means_no_extra_clause():
    report = render_template_report(
        case_id="C",
        account_id="A",
        window_start="s",
        window_end="e",
        alert_score=0.5,
        summary={
            "transaction_count": 10,
            "sent_count": 6,
            "received_count": 4,
            "self_transfer_count": 0,
            "by_currency": [],
            "transaction_ids": [],
        },
        summary_evidence_id="E",
    )
    assert "both sides" not in report["findings"][0]["statement"]
