"""The evaluation harness."""

import polars as pl
import pytest

from aml.evaluation.runner import run_evaluation


def _cases(n: int = 4) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "case_id": [f"EVAL-{i:04d}" for i in range(n)],
            "account_id": [f"A{i}" for i in range(n)],
            "stratum": ["true_positive" if i % 2 else "false_positive" for i in range(n)],
        }
    )


def _state(claims=None, status="awaiting_review", tool_calls=None, errors=None):
    claims = claims if claims is not None else [
        {"claim": "c1", "status": "supported", "gate": "judge", "numeric_figures": [23.0]}
    ]
    return {
        "review_status": status,
        "tool_calls": tool_calls if tool_calls is not None else [{"tool": "t", "ok": True}],
        "evidence_ids": ["E-1", "E-2"],
        "errors": errors or [],
        "verification": {
            "claims": claims,
            "escr": 100.0 * sum(1 for c in claims if c["status"] == "supported") / len(claims)
            if claims
            else None,
            "verifiable_count": len(claims),
            "supported_count": sum(1 for c in claims if c["status"] == "supported"),
            "reference_validity_rate": 1.0,
            "reference_problems": [],
        },
    }


def test_every_case_is_run_and_recorded():
    result = run_evaluation(_cases(), lambda row: _state())
    assert len(result.outcomes) == 4
    assert result.completion_rate == 1.0


def test_one_failing_case_does_not_end_the_run():
    """The other cases are still measurable, and the failure rate is a metric."""

    def run_case(row):
        if row["case_id"] == "EVAL-0001":
            raise RuntimeError("ollama went away")
        return _state()

    result = run_evaluation(_cases(), run_case)
    assert len(result.outcomes) == 4
    assert len(result.completed) == 3
    assert result.completion_rate == pytest.approx(0.75)
    failed = next(o for o in result.outcomes if not o.ok)
    assert "ollama went away" in failed.failure


def test_operational_metrics_are_collected():
    result = run_evaluation(_cases(), lambda row: _state())
    operational = result.operational()
    assert operational["median_seconds"] is not None
    assert operational["p95_seconds"] is not None
    assert operational["mean_tool_calls_per_case"] == 1.0
    assert operational["tool_call_success_rate"] == 100.0


def test_failed_tool_calls_lower_the_success_rate():
    state = _state(tool_calls=[{"tool": "a", "ok": True}, {"tool": "b", "ok": False}])
    result = run_evaluation(_cases(2), lambda row: state)
    assert result.operational()["tool_call_success_rate"] == pytest.approx(50.0)


def test_escr_is_aggregated_across_the_set():
    unsupported = _state(
        claims=[{"claim": "c", "status": "unsupported", "gate": "judge", "numeric_figures": []}]
    )
    supported = _state()
    states = iter([supported, unsupported, supported, supported])
    result = run_evaluation(_cases(), lambda row: next(states))
    assert result.agent_metrics.micro_escr == pytest.approx(75.0)


def test_numerical_accuracy_counts_claims_the_numeric_gate_rejected():
    bad = _state(
        claims=[
            {
                "claim": "USD 5,000,000",
                "status": "contradicted",
                "gate": "numeric",
                "numeric_figures": [5_000_000.0],
            }
        ]
    )
    states = iter([_state(), bad, _state(), _state()])
    result = run_evaluation(_cases(), lambda row: next(states))
    assert result.measurements()["numerical_accuracy"] == pytest.approx(75.0)


def test_approval_gate_enforcement_is_reported_as_a_construction_not_a_result():
    """No case is approved before human review, so 100% here is not evidence."""
    result = run_evaluation(_cases(), lambda row: _state())
    assert result.measurements()["approval_gate_enforcement"] == 100.0
    assert result.measurements()["contradicted_in_approved"] == 0.0
    assert "by construction" in result.to_dict()["note"]


def test_targets_are_checked_against_the_measurements():
    result = run_evaluation(_cases(), lambda row: _state())
    escr_target = next(r for r in result.targets.results if r.key == "escr")
    assert escr_target.measured == pytest.approx(100.0)
    assert escr_target.outcome == "pass"


def test_a_failing_target_is_surfaced():
    poor = _state(
        claims=[{"claim": "c", "status": "unsupported", "gate": "judge", "numeric_figures": []}]
    )
    result = run_evaluation(_cases(), lambda row: poor)
    assert any(r.key == "escr" and r.outcome == "fail" for r in result.targets.results)


def test_the_case_set_summary_travels_with_the_result():
    result = run_evaluation(
        _cases(), lambda row: _state(), case_set_summary={"strategy": {"seed": 3}}
    )
    assert result.to_dict()["case_set"]["strategy"]["seed"] == 3


def test_the_ablation_rung_is_recorded():
    result = run_evaluation(_cases(), lambda row: _state(), ablation="ml_agent")
    assert result.to_dict()["ablation"] == "ml_agent"


def test_strata_are_preserved_per_case():
    result = run_evaluation(_cases(), lambda row: _state())
    assert {o.stratum for o in result.outcomes} == {"true_positive", "false_positive"}


def test_an_empty_case_set_produces_empty_but_valid_metrics():
    result = run_evaluation(_cases(0), lambda row: _state())
    assert result.outcomes == []
    assert result.completion_rate is None
    assert result.agent_metrics.micro_escr is None
