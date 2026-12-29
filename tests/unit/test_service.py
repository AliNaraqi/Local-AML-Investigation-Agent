"""Case scoping and evidence recording in the investigation service."""

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from aml.evidence.ledger import EvidenceLedger
from aml.features.build import build_features
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.service import CaseRegistration, InvestigationService


@pytest.fixture
def service(raw_dir: Path, out_dir: Path, tmp_path: Path) -> InvestigationService:
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    build_features(out_dir / "HI-Small")
    svc = InvestigationService(
        out_dir / "HI-Small",
        EvidenceLedger(tmp_path / "evidence.sqlite"),
        dataset_version="HI-Small@test",
    )
    svc.register_case(
        CaseRegistration(
            case_id="CASE-001",
            account_id="21174:800737690",
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
            alert_score=0.91,
            model_name="xgboost",
        )
    )
    return svc


def test_every_retrieval_produces_a_citable_record(service):
    record = service.get_transaction_summary("CASE-001")
    assert record.evidence_id == "CASE-001-E-001"
    assert record.tool == "get_transaction_summary"
    assert record.dataset_version == "HI-Small@test"
    assert record.evidence_hash


def test_an_unregistered_case_cannot_retrieve_anything(service):
    """Authorization lives here, not in the model's cooperation."""
    for call in (
        lambda: service.get_account_profile("CASE-999"),
        lambda: service.get_transactions("CASE-999"),
        lambda: service.get_transaction_summary("CASE-999"),
        lambda: service.get_counterparties("CASE-999"),
        lambda: service.get_account_network("CASE-999"),
        lambda: service.analyze_behavior("CASE-999"),
    ):
        with pytest.raises(PermissionError, match="CASE-999"):
            call()


def test_a_tool_argument_cannot_widen_the_case_scope(service):
    """There is no account or window parameter to override — by design."""
    import inspect

    for name in (
        "get_account_profile",
        "get_transactions",
        "get_transaction_summary",
        "get_counterparties",
        "get_account_network",
        "analyze_behavior",
    ):
        parameters = set(inspect.signature(getattr(service, name)).parameters)
        assert not parameters & {"account_id", "window_start", "window_end", "scope"}, name


def test_the_recorded_scope_comes_from_the_registration(service):
    record = service.get_transactions("CASE-001")
    assert record.parameters["account_id"] == "21174:800737690"
    assert record.parameters["window_start"] == "2022-09-01T00:00:00"


def test_a_failing_tool_records_an_error_and_re_raises(service):
    with pytest.raises(ValueError, match="hop"):
        service.get_account_network("CASE-001", hops=9)

    records = service.ledger.list_for_case("CASE-001")
    assert len(records) == 1
    assert records[0].is_error
    assert records[0].result == {}
    assert "hop" in records[0].error


def test_evidence_is_readable_within_its_case(service):
    written = service.get_transaction_summary("CASE-001")
    read = service.get_evidence("CASE-001", written.evidence_id)
    assert read.evidence_id == written.evidence_id


def test_evidence_is_not_readable_from_another_case(service):
    written = service.get_transaction_summary("CASE-001")
    service.register_case(
        CaseRegistration(
            case_id="CASE-002",
            account_id="10:8000EBD30",
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
        )
    )
    with pytest.raises(PermissionError, match="CASE-002"):
        service.get_evidence("CASE-002", written.evidence_id)


def test_re_reading_evidence_does_not_create_a_new_record(service):
    """Otherwise a verification pass would inflate its own denominator."""
    written = service.get_transaction_summary("CASE-001")
    service.get_evidence("CASE-001", written.evidence_id)
    assert len(service.ledger.list_for_case("CASE-001")) == 1


def test_registering_the_same_case_twice_is_refused(service):
    with pytest.raises(ValueError, match="already registered"):
        service.register_case(
            CaseRegistration(
                case_id="CASE-001",
                account_id="10:8000EBD30",
                window_start=datetime(2022, 9, 1),
                window_end=datetime(2022, 9, 8),
            )
        )


def test_policy_retrieval_is_recorded_like_any_other_evidence(service):
    record = service.retrieve_policy("CASE-001", "currency")
    assert record.tool == "retrieve_policy"
    assert "per currency" in record.result["body"]
    assert record.result["version"]


def test_summary_totals_are_recorded_with_the_ids_behind_them(service):
    record = service.get_transaction_summary("CASE-001")
    assert record.transaction_ids
    assert len(record.transaction_ids) == record.result["transaction_count"]


# --- model explanation ------------------------------------------------------


@pytest.fixture
def service_with_model(raw_dir: Path, out_dir: Path, tmp_path: Path):
    """A service whose dataset has a fitted model behind it."""
    import numpy as np

    from aml.detection.explain import save_model
    from aml.detection.models import build_model

    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    build_features(out_dir / "HI-Small")

    # A model fitted on the fixture's own feature width, so the matrix lines up.
    from aml.detection.dataset import CATEGORICAL_COLUMNS, IDENTITY_COLUMNS

    features = pl.read_parquet(out_dir / "HI-Small" / "features.parquet")
    numeric = [
        c
        for c, dtype in features.schema.items()
        if c not in IDENTITY_COLUMNS and c not in CATEGORICAL_COLUMNS and dtype.is_numeric()
    ]
    n_indicators = sum(features[c].n_unique() for c in CATEGORICAL_COLUMNS)
    width = len(numeric) + n_indicators

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, width)).astype(np.float32)
    y = np.zeros(200, dtype=np.int8)
    y[:20] = 1
    X[y == 1] += 2.0
    model = build_model("lightgbm", n_positive=20, n_negative=180, seed=0).fit(X, y)
    indicator_names = [
        f"{column}={value}"
        for column in CATEGORICAL_COLUMNS
        for value in sorted(features[column].unique().to_list())
    ]
    model_path = save_model(
        model,
        tmp_path / "models",
        dataset="HI-Small",
        seed=0,
        feature_names=[*numeric, *indicator_names],
        categories={
            c: sorted(features[c].unique().to_list()) for c in CATEGORICAL_COLUMNS
        },
    )

    svc = InvestigationService(
        out_dir / "HI-Small",
        EvidenceLedger(tmp_path / "evidence.sqlite"),
        dataset_version="HI-Small@test",
        model_path=model_path,
    )
    svc.register_case(
        CaseRegistration(
            case_id="CASE-001",
            account_id="21174:800737690",
            window_start=datetime(2022, 9, 1),
            window_end=datetime(2022, 9, 8),
        )
    )
    return svc


def test_explanation_is_recorded_with_its_contributions(service_with_model):
    # Source row 2 is the case account's ACH transfer at 00:06.
    record = service_with_model.get_model_explanation("CASE-001", "HI-Small-00000002", top_n=5)
    assert record.tool == "get_model_explanation"
    assert record.result["contributions"]
    assert len(record.result["contributions"]) == 5
    assert record.transaction_ids == ["HI-Small-00000002"]


def test_explanation_refuses_a_transaction_outside_the_case(service_with_model):
    """Transaction ids are predictable, so this is a real escape route.

    Source row 0 is a different account's self-transfer: a real row, readable
    by the dataset, and correctly refused to this case.
    """
    with pytest.raises(PermissionError, match="not within case"):
        service_with_model.get_model_explanation("CASE-001", "HI-Small-00000000")

    records = service_with_model.ledger.list_for_case("CASE-001")
    assert records[-1].is_error
    assert "not within case" in records[-1].error


def test_explanation_carries_the_not_evidence_caveat(service_with_model):
    record = service_with_model.get_model_explanation("CASE-001", "HI-Small-00000002")
    assert "not evidence of criminal intent" in record.result["note"]
