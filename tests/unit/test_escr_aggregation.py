"""Aggregating ESCR and the other agent metrics across cases."""

import pytest

from aml.evaluation.escr import AgentMetrics, aggregate_cases


def _case(case_id: str, supported: int, total: int, **extra):
    """One case's verification record, in the shape the graph stores."""
    claims = [
        {"claim": f"c{i}", "status": "supported" if i < supported else "unsupported",
         "reason": "", "gate": "judge"}
        for i in range(total)
    ]
    return {
        "case_id": case_id,
        "verification": {
            "claims": claims,
            "escr": (100.0 * supported / total) if total else None,
            "verifiable_count": total,
            "supported_count": supported,
            "reference_validity_rate": 1.0,
            "reference_problems": [],
        },
        **extra,
    }


# --- micro vs macro ---------------------------------------------------------


def test_micro_escr_pools_claims_across_cases():
    """18 of 20 claims overall, regardless of how they are distributed."""
    metrics = aggregate_cases([_case("A", 9, 10), _case("B", 9, 10)])
    assert metrics.micro_escr == pytest.approx(90.0)


def test_macro_escr_averages_per_case_rates():
    """A 1-claim case counts as much as a 19-claim one."""
    metrics = aggregate_cases([_case("A", 1, 1), _case("B", 0, 19)])
    assert metrics.micro_escr == pytest.approx(5.0)
    assert metrics.macro_escr == pytest.approx(50.0)


def test_micro_and_macro_are_both_reported():
    """Plan 5.2 requires both; one alone is misleading."""
    metrics = aggregate_cases([_case("A", 9, 10), _case("B", 1, 2)])
    assert metrics.micro_escr is not None
    assert metrics.macro_escr is not None


def test_cases_with_no_verifiable_claims_are_excluded_from_macro_and_counted():
    """An undefined rate must not be averaged in as 100% (plan 5.2)."""
    metrics = aggregate_cases([_case("A", 2, 2), _case("B", 0, 0)])
    assert metrics.macro_escr == pytest.approx(100.0)
    assert metrics.evaluable_case_count == 1
    assert metrics.empty_case_count == 1


def test_an_all_empty_set_has_undefined_rates_rather_than_perfect_ones():
    metrics = aggregate_cases([_case("A", 0, 0)])
    assert metrics.micro_escr is None
    assert metrics.macro_escr is None
    assert metrics.empty_case_count == 1


def test_no_cases_at_all_is_handled():
    metrics = aggregate_cases([])
    assert isinstance(metrics, AgentMetrics)
    assert metrics.case_count == 0
    assert metrics.micro_escr is None


# --- the metrics that stop ESCR being gamed ---------------------------------


def test_material_unsupported_claims_are_counted():
    """Plan 5.2: otherwise an agent inflates ESCR by making fewer claims."""
    metrics = aggregate_cases([_case("A", 8, 10), _case("B", 10, 10)])
    assert metrics.unsupported_claim_count == 2


def test_claims_per_case_is_reported_so_terseness_is_visible():
    metrics = aggregate_cases([_case("A", 1, 1), _case("B", 19, 19)])
    assert metrics.micro_escr == pytest.approx(100.0)
    # Perfect ESCR, but one case said almost nothing.
    assert metrics.mean_claims_per_case == pytest.approx(10.0)
    assert metrics.min_claims_per_case == 1


def test_contradicted_claims_are_counted_separately_from_unsupported():
    case = _case("A", 0, 1)
    case["verification"]["claims"][0]["status"] = "contradicted"
    metrics = aggregate_cases([case])
    assert metrics.contradicted_claim_count == 1
    assert metrics.unsupported_claim_count == 0


def test_reference_validity_is_aggregated():
    a = _case("A", 1, 1)
    b = _case("B", 1, 1)
    b["verification"]["reference_validity_rate"] = 0.5
    metrics = aggregate_cases([a, b])
    assert metrics.mean_reference_validity == pytest.approx(0.75)


def test_cases_with_citation_problems_are_counted():
    case = _case("A", 1, 1)
    case["verification"]["reference_problems"] = [
        {"evidence_id": "E-9", "kind": "missing", "detail": "nope"}
    ]
    metrics = aggregate_cases([case])
    assert metrics.cases_with_citation_problems == 1


# --- uncertainty ------------------------------------------------------------


def test_a_confidence_interval_is_reported_by_case_level_resampling():
    """Plan 5.3: resample cases, not claims — claims repeat within a case."""
    cases = [_case(f"C{i}", 8, 10) for i in range(20)]
    metrics = aggregate_cases(cases, bootstrap_samples=200, seed=0)
    low, high = metrics.micro_escr_ci
    assert low <= metrics.micro_escr <= high
    assert 0 <= low <= 100 and 0 <= high <= 100


def test_the_interval_is_reproducible_for_a_fixed_seed():
    cases = [_case(f"C{i}", 7, 10) for i in range(15)]
    first = aggregate_cases(cases, bootstrap_samples=200, seed=5).micro_escr_ci
    second = aggregate_cases(cases, bootstrap_samples=200, seed=5).micro_escr_ci
    assert first == second


def test_an_interval_is_wider_for_fewer_cases():
    many = aggregate_cases(
        [_case(f"C{i}", 8, 10) for i in range(40)], bootstrap_samples=300, seed=0
    )
    few = aggregate_cases(
        [_case(f"C{i}", 8, 10) for i in range(5)], bootstrap_samples=300, seed=0
    )
    assert (few.micro_escr_ci[1] - few.micro_escr_ci[0]) >= (
        many.micro_escr_ci[1] - many.micro_escr_ci[0]
    )


def test_no_interval_is_claimed_without_enough_cases():
    metrics = aggregate_cases([_case("A", 1, 1)], bootstrap_samples=100, seed=0)
    assert metrics.micro_escr_ci == (None, None)


def test_the_summary_is_serialisable():
    metrics = aggregate_cases([_case("A", 9, 10)])
    payload = metrics.to_dict()
    assert payload["micro_escr"] == pytest.approx(90.0)
    assert "unsupported_claim_count" in payload
