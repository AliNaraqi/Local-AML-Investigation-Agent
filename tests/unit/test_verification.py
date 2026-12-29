"""The three verification gates and ESCR."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.evidence.ledger import EvidenceLedger
from aml.reporting.verification import (
    CONTRADICTED,
    PARTIALLY_SUPPORTED,
    SUPPORTED,
    UNSUPPORTED,
    verify_report,
)

WINDOW_START = datetime(2022, 9, 8)
WINDOW_END = datetime(2022, 9, 15)


@pytest.fixture
def ledger(tmp_path: Path) -> EvidenceLedger:
    led = EvidenceLedger(tmp_path / "evidence.sqlite")
    led.record(
        case_id="CASE-001",
        tool="get_transaction_summary",
        source="transactions",
        parameters={},
        result={"transaction_count": 23, "sent_count": 16, "received_count": 7},
        as_of=datetime(2022, 9, 15),
    )
    led.record(
        case_id="CASE-001",
        tool="analyze_behavior",
        source="transactions",
        parameters={},
        result={"window": {"counterparty_count": 5}},
        as_of=datetime(2022, 9, 15),
    )
    return led


def _verify(ledger, findings, judge=None):
    return verify_report(
        findings=findings,
        ledger=ledger,
        case_id="CASE-001",
        window_start=WINDOW_START,
        window_end=WINDOW_END,
        judge=judge,
    )


def _always(status, reason="ok"):
    return lambda claim, evidence: (status, reason)


def _fact(statement, evidence_ids):
    return {"statement": statement, "kind": "fact", "evidence_ids": evidence_ids}


# --- gate ordering ----------------------------------------------------------


def test_a_broken_citation_fails_before_any_judgement(ledger):
    """The judge must never see a claim whose citation is unusable."""
    seen = []

    def judge(claim, evidence):
        seen.append(claim)
        return (SUPPORTED, "ok")

    report = _verify(ledger, [_fact("There were 23 transactions.", ["CASE-001-E-9"])], judge)
    assert report.claims[0].status == UNSUPPORTED
    assert report.claims[0].gate == "references"
    assert seen == []


def test_a_fabricated_figure_fails_before_any_judgement(ledger):
    """Arithmetic is settled deterministically, never by a model."""
    seen = []

    def judge(claim, evidence):
        seen.append(claim)
        return (SUPPORTED, "looks fine to me")

    report = _verify(
        ledger, [_fact("The account sent USD 5,000,000.", ["CASE-001-E-001"])], judge
    )
    assert report.claims[0].status == CONTRADICTED
    assert report.claims[0].gate == "numeric"
    assert report.claims[0].unmatched_figures == [5_000_000.0]
    assert seen == []


def test_a_claim_clearing_both_gates_reaches_the_judge(ledger):
    report = _verify(
        ledger,
        [_fact("There were 23 transactions.", ["CASE-001-E-001"])],
        _always(SUPPORTED, "matches transaction_count"),
    )
    assert report.claims[0].status == SUPPORTED
    assert report.claims[0].gate == "judge"


def test_a_claim_citing_nothing_is_unsupported(ledger):
    report = _verify(ledger, [{"statement": "Something happened.", "kind": "fact"}])
    assert report.claims[0].status == UNSUPPORTED


def test_an_unknown_judge_status_does_not_pass_a_claim(ledger):
    report = _verify(
        ledger,
        [_fact("There were 23 transactions.", ["CASE-001-E-001"])],
        _always("probably true"),
    )
    assert report.claims[0].status == UNSUPPORTED


def test_without_a_judge_a_claim_is_only_partially_supported(ledger):
    """Figures checking out is not the same as the sentence being right."""
    report = _verify(ledger, [_fact("There were 23 transactions.", ["CASE-001-E-001"])])
    assert report.claims[0].status == PARTIALLY_SUPPORTED
    assert report.escr == 0.0


# --- scope ------------------------------------------------------------------


def test_only_factual_findings_are_verified(ledger):
    report = _verify(
        ledger,
        [
            _fact("There were 23 transactions.", ["CASE-001-E-001"]),
            {"statement": "This resembles layering.", "kind": "inference"},
            {"statement": "The account may be a conduit.", "kind": "hypothesis"},
        ],
        _always(SUPPORTED),
    )
    assert report.verifiable_count == 1


def test_a_compound_statement_is_split_into_several_claims(ledger):
    """Otherwise one sentence gets one verdict for several assertions."""
    report = _verify(
        ledger,
        [
            _fact(
                "There were 23 transactions and the account reached 5 counterparties.",
                ["CASE-001-E-001", "CASE-001-E-002"],
            )
        ],
        _always(SUPPORTED),
    )
    assert report.verifiable_count == 2
    assert all(c.source_statement.startswith("There were 23") for c in report.claims)


def test_each_split_claim_is_verified_against_the_same_citations(ledger):
    report = _verify(
        ledger,
        [
            _fact(
                "There were 23 transactions and the account reached 99 counterparties.",
                ["CASE-001-E-001", "CASE-001-E-002"],
            )
        ],
        _always(SUPPORTED),
    )
    statuses = {c.status for c in report.claims}
    assert SUPPORTED in statuses
    assert CONTRADICTED in statuses


# --- ESCR -------------------------------------------------------------------


def test_escr_counts_only_fully_supported_claims(ledger):
    findings = [
        _fact("There were 23 transactions.", ["CASE-001-E-001"]),
        _fact("There were 16 outgoing transactions.", ["CASE-001-E-001"]),
        _fact("The account sent USD 777.", ["CASE-001-E-001"]),
    ]
    report = _verify(ledger, findings, _always(SUPPORTED))
    assert report.verifiable_count == 3
    assert report.supported_count == 2
    assert report.escr == pytest.approx(200 / 3)


def test_escr_is_undefined_rather_than_perfect_for_an_empty_report(ledger):
    """Plan section 5.2: a report with no verifiable claims has undefined ESCR."""
    report = _verify(ledger, [], _always(SUPPORTED))
    assert report.escr is None
    assert report.verifiable_count == 0


def test_escr_is_a_percentage(ledger):
    report = _verify(
        ledger, [_fact("There were 23 transactions.", ["CASE-001-E-001"])], _always(SUPPORTED)
    )
    assert report.escr == 100.0


# --- outputs ----------------------------------------------------------------


def test_unresolved_statements_name_the_original_sentence(ledger):
    report = _verify(
        ledger, [_fact("The account sent USD 777.", ["CASE-001-E-001"])], _always(SUPPORTED)
    )
    assert report.unresolved_statements == ["The account sent USD 777."]
    assert report.contradicted_statements == ["The account sent USD 777."]


def test_the_report_serialises_for_a_run_record(ledger):
    report = _verify(
        ledger, [_fact("There were 23 transactions.", ["CASE-001-E-001"])], _always(SUPPORTED)
    )
    payload = report.to_dict()
    assert payload["escr"] == 100.0
    assert payload["reference_validity_rate"] == 1.0
    assert payload["claims"][0]["gate"] == "judge"


def test_reference_problems_are_reported_alongside_claims(ledger):
    report = _verify(ledger, [_fact("There were 23 transactions.", ["CASE-OTHER-E-001"])])
    assert report.references.problems
    assert report.to_dict()["reference_problems"][0]["kind"] == "missing"
