"""Human claim annotation and judge validation."""

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from aml.evaluation.annotation import (
    ANNOTATION_COLUMNS,
    AnnotationError,
    build_annotation_sheet,
    load_annotations,
    score_judge_against_humans,
)
from aml.evidence.ledger import EvidenceLedger


@pytest.fixture
def ledger(tmp_path: Path) -> EvidenceLedger:
    led = EvidenceLedger(tmp_path / "evidence.sqlite")
    led.record(
        case_id="CASE-001",
        tool="get_transaction_summary",
        source="transactions",
        parameters={},
        result={"transaction_count": 23, "sent_count": 16},
        as_of=datetime(2022, 9, 15),
    )
    return led


def _case(case_id="CASE-001", claims=None):
    return {
        "case_id": case_id,
        "account_id": "1244:800A79350",
        "verification": {
            "claims": claims
            or [
                {
                    "claim": "There were 23 transactions.",
                    "status": "supported",
                    "reason": "matches transaction_count",
                    "gate": "judge",
                    "evidence_ids": ["CASE-001-E-001"],
                }
            ]
        },
    }


# --- the sheet --------------------------------------------------------------


def test_the_sheet_has_one_row_per_claim(ledger):
    sheet = build_annotation_sheet([_case()], ledger)
    assert sheet.height == 1
    assert set(ANNOTATION_COLUMNS) <= set(sheet.columns)


def test_the_sheet_shows_the_evidence_so_a_human_can_judge(ledger):
    sheet = build_annotation_sheet([_case()], ledger)
    row = sheet.to_dicts()[0]
    assert "transaction_count" in row["evidence"]
    assert "23" in row["evidence"]


def test_the_sheet_hides_the_judge_verdict(ledger):
    """The whole measurement is worthless if the annotator is anchored."""
    sheet = build_annotation_sheet([_case()], ledger)
    assert "status" not in sheet.columns
    assert "reason" not in sheet.columns
    assert "judge_status" not in sheet.columns
    serialised = str(sheet.to_dicts())
    assert "matches transaction_count" not in serialised


def test_the_sheet_leaves_the_human_columns_blank(ledger):
    sheet = build_annotation_sheet([_case()], ledger)
    row = sheet.to_dicts()[0]
    assert row["human_status"] == ""
    assert row["human_note"] == ""


def test_the_sheet_carries_a_stable_claim_key_for_rejoining(ledger):
    """The verdict is rejoined by key after annotation, not by row order."""
    sheet = build_annotation_sheet([_case()], ledger)
    assert sheet["claim_key"].n_unique() == sheet.height
    assert sheet["claim_key"][0].startswith("CASE-001")


def test_claims_from_several_cases_appear_together(ledger):
    ledger.record(
        case_id="CASE-002",
        tool="get_transaction_summary",
        source="transactions",
        parameters={},
        result={"transaction_count": 5},
        as_of=datetime(2022, 9, 15),
    )
    sheet = build_annotation_sheet(
        [
            _case(),
            _case(
                "CASE-002",
                [
                    {
                        "claim": "There were 5 transactions.",
                        "status": "supported",
                        "reason": "",
                        "gate": "judge",
                        "evidence_ids": ["CASE-002-E-001"],
                    }
                ],
            ),
        ],
        ledger,
    )
    assert set(sheet["case_id"]) == {"CASE-001", "CASE-002"}


def test_a_claim_citing_missing_evidence_says_so_rather_than_showing_nothing(ledger):
    sheet = build_annotation_sheet(
        [
            _case(
                claims=[
                    {
                        "claim": "Something happened.",
                        "status": "unsupported",
                        "reason": "",
                        "gate": "references",
                        "evidence_ids": ["CASE-001-E-999"],
                    }
                ]
            )
        ],
        ledger,
    )
    assert "not found" in sheet.to_dicts()[0]["evidence"].lower()


# --- reading annotations back -----------------------------------------------


def _write_sheet(path: Path, rows: list[dict]) -> Path:
    pl.DataFrame(rows).write_csv(path)
    return path


def test_annotations_round_trip(tmp_path: Path):
    path = _write_sheet(
        tmp_path / "a.csv",
        [
            {
                "claim_key": "CASE-001::0",
                "case_id": "CASE-001",
                "claim": "c",
                "evidence_ids": "E-1",
                "evidence": "...",
                "human_status": "supported",
                "human_note": "checked",
            }
        ],
    )
    loaded = load_annotations(path)
    assert loaded.height == 1
    assert loaded["human_status"][0] == "supported"


def test_unannotated_rows_are_dropped_and_counted(tmp_path: Path):
    """A blank row is "not yet annotated", not a verdict."""
    path = _write_sheet(
        tmp_path / "a.csv",
        [
            {
                "claim_key": "k1",
                "case_id": "C",
                "claim": "c",
                "evidence_ids": "E",
                "evidence": "x",
                "human_status": "supported",
                "human_note": "",
            },
            {
                "claim_key": "k2",
                "case_id": "C",
                "claim": "d",
                "evidence_ids": "E",
                "evidence": "x",
                "human_status": "",
                "human_note": "",
            },
        ],
    )
    loaded = load_annotations(path)
    assert loaded.height == 1
    assert loaded["claim_key"].to_list() == ["k1"]


def test_an_invalid_status_is_refused_with_the_row_named(tmp_path: Path):
    path = _write_sheet(
        tmp_path / "a.csv",
        [
            {
                "claim_key": "k1",
                "case_id": "C",
                "claim": "c",
                "evidence_ids": "E",
                "evidence": "x",
                "human_status": "probably ok",
                "human_note": "",
            }
        ],
    )
    with pytest.raises(AnnotationError, match="k1"):
        load_annotations(path)


def test_a_sheet_missing_the_human_column_is_refused(tmp_path: Path):
    path = _write_sheet(tmp_path / "a.csv", [{"claim_key": "k1", "claim": "c"}])
    with pytest.raises(AnnotationError, match="human_status"):
        load_annotations(path)


# --- agreement ---------------------------------------------------------------


def _judge(statuses: dict[str, str]) -> list[dict]:
    return [
        {"claim_key": key, "status": status, "claim": key} for key, status in statuses.items()
    ]


def _human(statuses: dict[str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "claim_key": list(statuses),
            "case_id": ["C"] * len(statuses),
            "claim": list(statuses),
            "human_status": list(statuses.values()),
        }
    )


def test_perfect_agreement_scores_one():
    # minimum=1: this tests the kappa arithmetic, not the sample-size guard.
    statuses = {"k1": "supported", "k2": "unsupported", "k3": "contradicted"}
    report = score_judge_against_humans(_human(statuses), _judge(statuses), minimum=1)
    assert report.raw_agreement == pytest.approx(1.0)
    assert report.cohens_kappa == pytest.approx(1.0)
    assert report.compared == 3


def test_total_disagreement_is_visible():
    human = _human({"k1": "supported", "k2": "supported"})
    judge = _judge({"k1": "unsupported", "k2": "unsupported"})
    report = score_judge_against_humans(human, judge, minimum=1)
    assert report.raw_agreement == pytest.approx(0.0)
    assert report.cohens_kappa <= 0.0


def test_kappa_discounts_agreement_expected_by_chance():
    """Raw agreement flatters a judge that always says the majority label."""
    human = _human({f"k{i}": "supported" for i in range(9)} | {"k9": "unsupported"})
    judge = _judge({f"k{i}": "supported" for i in range(10)})
    report = score_judge_against_humans(human, judge)
    assert report.raw_agreement == pytest.approx(0.9)
    assert report.cohens_kappa == pytest.approx(0.0, abs=1e-9)


def test_per_category_errors_show_where_the_judge_differs():
    human = _human({"k1": "unsupported", "k2": "unsupported", "k3": "supported"})
    judge = _judge({"k1": "supported", "k2": "supported", "k3": "supported"})
    report = score_judge_against_humans(human, judge, minimum=1)
    assert report.confusion[("unsupported", "supported")] == 2
    assert report.optimistic_count == 2
    assert report.pessimistic_count == 0


def test_a_judge_that_is_too_harsh_is_distinguished_from_one_too_lenient():
    human = _human({"k1": "supported", "k2": "supported"})
    judge = _judge({"k1": "unsupported", "k2": "contradicted"})
    report = score_judge_against_humans(human, judge, minimum=1)
    assert report.pessimistic_count == 2
    assert report.optimistic_count == 0


def test_claims_annotated_but_not_judged_are_reported_not_dropped_silently():
    human = _human({"k1": "supported", "k2": "supported"})
    judge = _judge({"k1": "supported"})
    report = score_judge_against_humans(human, judge, minimum=1)
    assert report.compared == 1
    assert report.unmatched_annotations == ["k2"]


def test_too_few_annotations_refuse_to_report_a_kappa():
    """A kappa from three claims is noise with a decimal point."""
    human = _human({"k1": "supported"})
    judge = _judge({"k1": "supported"})
    report = score_judge_against_humans(human, judge, minimum=10)
    assert report.cohens_kappa is None
    assert "at least 10" in report.caveat


def test_the_report_serialises():
    statuses = {f"k{i}": "supported" for i in range(12)}
    report = score_judge_against_humans(_human(statuses), _judge(statuses))
    payload = report.to_dict()
    assert payload["raw_agreement"] == pytest.approx(1.0)
    assert "confusion" in payload
