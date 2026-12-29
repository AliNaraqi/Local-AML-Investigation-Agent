"""The evidence ledger."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.evidence.ledger import EvidenceLedger


@pytest.fixture
def ledger(tmp_path: Path) -> EvidenceLedger:
    return EvidenceLedger(tmp_path / "evidence.sqlite")


def test_recording_returns_a_stable_case_scoped_id(ledger: EvidenceLedger):
    record = ledger.record(
        case_id="CASE-001",
        tool="get_transaction_summary",
        source="transactions",
        parameters={"account_id": "10:8000EBD30"},
        result={"transaction_count": 2, "total_amount": 32000, "currency": "USD"},
        dataset_version="example-release",
        as_of=datetime(2022, 9, 5, 12),
    )
    assert record.evidence_id == "CASE-001-E-001"
    assert record.case_id == "CASE-001"


def test_ids_increment_per_case_not_globally(ledger: EvidenceLedger):
    first = ledger.record(case_id="CASE-001", tool="t", source="s", parameters={}, result={})
    second = ledger.record(case_id="CASE-002", tool="t", source="s", parameters={}, result={})
    third = ledger.record(case_id="CASE-001", tool="t", source="s", parameters={}, result={})
    assert first.evidence_id == "CASE-001-E-001"
    assert second.evidence_id == "CASE-002-E-001"
    assert third.evidence_id == "CASE-001-E-002"


def test_a_record_round_trips_through_storage(ledger: EvidenceLedger):
    written = ledger.record(
        case_id="CASE-001",
        tool="get_transactions",
        source="transactions",
        parameters={"limit": 50},
        result={"rows": [{"transaction_id": "HI-Small-00000001"}]},
        transaction_ids=["HI-Small-00000001"],
    )
    read = ledger.get("CASE-001-E-001")
    assert read == written
    assert read.result["rows"][0]["transaction_id"] == "HI-Small-00000001"
    assert read.transaction_ids == ["HI-Small-00000001"]


def test_the_hash_covers_the_result_so_tampering_is_detectable(ledger: EvidenceLedger):
    record = ledger.record(
        case_id="CASE-001", tool="t", source="s", parameters={}, result={"total": 100}
    )
    assert len(record.evidence_hash) == 64
    other = ledger.record(
        case_id="CASE-002", tool="t", source="s", parameters={}, result={"total": 101}
    )
    assert record.evidence_hash != other.evidence_hash


def test_identical_queries_and_results_hash_identically(ledger: EvidenceLedger):
    a = ledger.record(case_id="C1", tool="t", source="s", parameters={"x": 1}, result={"v": 2})
    b = ledger.record(case_id="C2", tool="t", source="s", parameters={"x": 1}, result={"v": 2})
    assert a.evidence_hash == b.evidence_hash


def test_a_failed_tool_call_is_recorded_as_an_error_not_invented_evidence(
    ledger: EvidenceLedger,
):
    """Plan section 3: tool failures produce error records, never fabricated data."""
    record = ledger.record_error(
        case_id="CASE-001",
        tool="get_account_network",
        source="transactions",
        parameters={"hops": 5},
        error="hop limit exceeded: max 2",
    )
    assert record.is_error
    assert record.result == {}
    assert "hop limit" in record.error

    read = ledger.get(record.evidence_id)
    assert read.is_error


def test_retrieving_an_unknown_id_raises(ledger: EvidenceLedger):
    with pytest.raises(KeyError, match="CASE-001-E-999"):
        ledger.get("CASE-001-E-999")


def test_evidence_cannot_be_read_across_cases(ledger: EvidenceLedger):
    """Case scoping is enforced by the store, not by the model's good behaviour."""
    ledger.record(case_id="CASE-001", tool="t", source="s", parameters={}, result={})
    with pytest.raises(PermissionError, match="CASE-002"):
        ledger.get("CASE-001-E-001", case_id="CASE-002")


def test_listing_is_scoped_to_one_case(ledger: EvidenceLedger):
    ledger.record(case_id="CASE-001", tool="t", source="s", parameters={}, result={})
    ledger.record(case_id="CASE-001", tool="t", source="s", parameters={}, result={})
    ledger.record(case_id="CASE-002", tool="t", source="s", parameters={}, result={})
    assert len(ledger.list_for_case("CASE-001")) == 2
    assert len(ledger.list_for_case("CASE-002")) == 1


def test_records_are_immutable_once_written(ledger: EvidenceLedger):
    record = ledger.record(
        case_id="CASE-001", tool="t", source="s", parameters={}, result={"v": 1}
    )
    with pytest.raises(AttributeError):
        record.result = {"v": 2}


def test_a_record_carries_when_and_against_what_it_was_retrieved(ledger: EvidenceLedger):
    record = ledger.record(
        case_id="CASE-001",
        tool="t",
        source="s",
        parameters={},
        result={},
        dataset_version="HI-Small@abc123",
    )
    assert record.dataset_version == "HI-Small@abc123"
    assert record.retrieved_at is not None


def test_the_store_survives_being_reopened(ledger: EvidenceLedger, tmp_path: Path):
    ledger.record(case_id="CASE-001", tool="t", source="s", parameters={}, result={"v": 1})
    reopened = EvidenceLedger(tmp_path / "evidence.sqlite")
    assert reopened.get("CASE-001-E-001").result == {"v": 1}
    # And ids continue from where they left off rather than colliding.
    assert reopened.record(
        case_id="CASE-001", tool="t", source="s", parameters={}, result={}
    ).evidence_id == "CASE-001-E-002"
