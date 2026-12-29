"""The dashboard's read layer — tested without Streamlit."""

import json
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from aml.dashboard.queries import (
    DashboardData,
    load_agent_observability,
    load_alert_queue,
    load_case_index,
    load_model_performance,
)


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    """A processed directory holding the artifacts the dashboard reads."""
    root = tmp_path / "processed"
    dataset = "HI-Small"

    alerts = root / "alerts" / dataset
    alerts.mkdir(parents=True)
    pl.DataFrame(
        {
            "account_id": ["A1", "A2", "A3"],
            "window_index": [0, 0, 1],
            "window_start": [datetime(2022, 9, 8)] * 3,
            "window_end": [datetime(2022, 9, 15)] * 3,
            "alert_score": [0.99, 0.71, 0.55],
            "scored_transaction_count": [19, 7, 3],
            "transaction_ids": [["T1"], ["T2"], ["T3"]],
            "alert_basis": ["max_score"] * 3,
        }
    ).write_parquet(alerts / "xgboost-seed0-test-alerts.parquet")

    runs = root / "runs" / dataset
    runs.mkdir(parents=True)
    (runs / "xgboost-seed0.json").write_text(
        json.dumps(
            {
                "model_name": "xgboost",
                "seed": 0,
                "threshold": 0.13,
                "fit_seconds": 106.2,
                "test": {
                    "roc_auc": 0.9873,
                    "average_precision": 0.7042,
                    "at_threshold": {
                        "f1": 0.6601,
                        "precision": 0.6469,
                        "recall": 0.6739,
                        "flagged": 1872,
                    },
                },
            }
        )
    )
    return root


def test_the_alert_queue_is_ordered_by_score(processed: Path):
    queue = load_alert_queue(processed, "HI-Small", "xgboost", 0)
    assert queue["alert_score"].to_list() == [0.99, 0.71, 0.55]


def test_the_alert_queue_carries_what_an_analyst_triages_on(processed: Path):
    queue = load_alert_queue(processed, "HI-Small", "xgboost", 0)
    for column in ("account_id", "alert_score", "window_start", "scored_transaction_count"):
        assert column in queue.columns


def test_a_missing_alert_file_is_an_empty_queue_not_a_crash(tmp_path: Path):
    """A dashboard must open before any pipeline has been run."""
    queue = load_alert_queue(tmp_path, "HI-Small", "xgboost", 0)
    assert queue.height == 0
    assert "account_id" in queue.columns


def test_case_status_is_joined_onto_the_queue(processed: Path, tmp_path: Path):
    cases = pl.DataFrame(
        {
            "case_id": ["EVAL-0000"],
            "account_id": ["A1"],
            "window_index": [0],
            "review_status": ["awaiting_review"],
            "report_version": [1],
            "escr": [100.0],
        }
    )
    queue = load_alert_queue(processed, "HI-Small", "xgboost", 0, cases=cases)
    first = queue.filter(pl.col("account_id") == "A1").to_dicts()[0]
    assert first["review_status"] == "awaiting_review"
    assert first["case_id"] == "EVAL-0000"
    # Un-investigated alerts are labelled, not left null.
    other = queue.filter(pl.col("account_id") == "A2").to_dicts()[0]
    assert other["review_status"] == "not investigated"


def test_model_performance_pairs_measured_with_published(processed: Path):
    performance = load_model_performance(processed, "HI-Small", 0)
    sources = set(performance["source"])
    assert any("published" in s for s in sources)
    assert any("measured" in s for s in sources)
    measured = performance.filter(pl.col("model") == "xgboost").to_dicts()[0]
    assert measured["f1_percent"] == pytest.approx(66.01)


def test_model_performance_shows_published_baselines_without_any_runs(tmp_path: Path):
    """The panel stays informative on a fresh clone: published figures are known
    regardless of whether anything has been trained locally.
    """
    performance = load_model_performance(tmp_path, "HI-Small", 0)
    assert performance.height == 5  # the paper's five HI-Small models
    assert set(performance["source"]) == {"published (Altman et al. 2023)"}


def test_model_performance_is_empty_for_a_dataset_with_no_published_figures(
    tmp_path: Path,
):
    assert load_model_performance(tmp_path, "HI-Medium", 0).height == 0


def test_agent_observability_summarises_tool_and_claim_outcomes():
    cases = [
        {
            "case_id": "C1",
            "review_status": "approved",
            "seconds": 600.0,
            "tool_calls": [{"tool": "get_transaction_summary", "ok": True}],
            "verification": {
                "claims": [{"claim": "c", "status": "supported"}],
                "escr": 100.0,
                "reference_validity_rate": 1.0,
                "reference_problems": [],
            },
        },
        {
            "case_id": "C2",
            "review_status": "awaiting_review",
            "seconds": 900.0,
            "tool_calls": [
                {"tool": "get_account_network", "ok": False, "error": "hop limit"},
                {"tool": "get_transaction_summary", "ok": True},
            ],
            "verification": {
                "claims": [{"claim": "d", "status": "contradicted"}],
                "escr": 0.0,
                "reference_validity_rate": 1.0,
                "reference_problems": [],
            },
        },
    ]
    observability = load_agent_observability(cases)
    assert observability["case_count"] == 2
    assert observability["tool_success_rate"] == pytest.approx(200 / 3)
    assert observability["micro_escr"] == pytest.approx(50.0)
    assert observability["median_seconds"] == pytest.approx(750.0)  # median of 600, 900
    assert observability["review_outcomes"]["approved"] == 1
    assert observability["failing_tools"]["get_account_network"] == 1


def test_agent_observability_handles_no_cases():
    observability = load_agent_observability([])
    assert observability["case_count"] == 0
    assert observability["micro_escr"] is None


def test_the_case_index_is_empty_when_no_cases_exist(tmp_path: Path):
    assert load_case_index(tmp_path / "nothing.sqlite").height == 0


def test_dashboard_data_bundles_everything_a_page_needs(processed: Path):
    data = DashboardData.load(processed, "HI-Small", "xgboost", 0)
    assert data.dataset == "HI-Small"
    assert data.alerts.height == 3
    assert data.model_performance.height > 0
    assert isinstance(data.observability, dict)
