"""Citation integrity: does a cited evidence id mean what the report implies."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.evidence.ledger import EvidenceLedger
from aml.reporting.references import ReferenceProblem, check_evidence_references


@pytest.fixture
def ledger(tmp_path: Path) -> EvidenceLedger:
    led = EvidenceLedger(tmp_path / "evidence.sqlite")
    led.record(
        case_id="CASE-001",
        tool="get_transaction_summary",
        source="transactions",
        parameters={},
        result={"transaction_count": 23},
        as_of=datetime(2022, 9, 15),
    )
    led.record(
        case_id="CASE-001",
        tool="get_account_network",
        source="transactions",
        parameters={},
        result={},
        as_of=datetime(2022, 9, 15),
    )
    led.record_error(
        case_id="CASE-001",
        tool="get_account_network",
        source="transactions",
        parameters={"hops": 9},
        error="hop limit exceeded",
    )
    led.record(
        case_id="CASE-OTHER",
        tool="get_transaction_summary",
        source="transactions",
        parameters={},
        result={"transaction_count": 1},
        as_of=datetime(2022, 9, 15),
    )
    return led


def _check(ledger, cited, **kwargs):
    return check_evidence_references(
        cited_ids=cited,
        ledger=ledger,
        case_id="CASE-001",
        window_start=datetime(2022, 9, 8),
        window_end=datetime(2022, 9, 15),
        **kwargs,
    )


def test_a_valid_citation_raises_no_problem(ledger):
    assert _check(ledger, ["CASE-001-E-001"]).problems == []


def test_a_nonexistent_citation_is_caught(ledger):
    report = _check(ledger, ["CASE-001-E-999"])
    assert report.problems
    assert report.problems[0].kind == "missing"
    assert "CASE-001-E-999" in report.problems[0].detail


def test_a_citation_belonging_to_another_case_is_caught(ledger):
    """The id exists, so a naive existence check would pass it."""
    report = _check(ledger, ["CASE-OTHER-E-001"])
    assert report.problems[0].kind == "wrong_case"


def test_citing_an_error_record_as_support_is_caught(ledger):
    """An error record proves a tool failed, not that anything is true."""
    report = _check(ledger, ["CASE-001-E-003"])
    assert report.problems[0].kind == "error_record"


def test_evidence_retrieved_outside_the_window_is_caught(ledger):
    report = check_evidence_references(
        cited_ids=["CASE-001-E-001"],
        ledger=ledger,
        case_id="CASE-001",
        window_start=datetime(2022, 9, 1),
        window_end=datetime(2022, 9, 5),
    )
    assert report.problems[0].kind == "outside_window"


def test_every_problem_names_the_offending_id(ledger):
    report = _check(ledger, ["CASE-001-E-999", "CASE-OTHER-E-001"])
    assert {p.evidence_id for p in report.problems} == {
        "CASE-001-E-999",
        "CASE-OTHER-E-001",
    }


def test_the_report_counts_valid_and_invalid_references(ledger):
    report = _check(ledger, ["CASE-001-E-001", "CASE-001-E-999"])
    assert report.checked == 2
    assert report.valid == 1
    assert report.validity_rate == pytest.approx(0.5)


def test_full_validity_is_the_acceptance_target(ledger):
    """Plan section 5.4 sets valid evidence references at 100%."""
    report = _check(ledger, ["CASE-001-E-001", "CASE-001-E-002"])
    assert report.all_valid
    assert report.validity_rate == 1.0


def test_no_citations_is_vacuously_valid_but_reported_as_empty(ledger):
    report = _check(ledger, [])
    assert report.checked == 0
    assert report.all_valid
    assert report.validity_rate is None


def test_problems_are_serialisable_for_a_run_record(ledger):
    problem = _check(ledger, ["CASE-001-E-999"]).problems[0]
    assert isinstance(problem, ReferenceProblem)
    assert set(problem.to_dict()) == {"evidence_id", "kind", "detail"}
