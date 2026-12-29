"""The acceptance-target check."""

from aml.evaluation.targets import TARGET_KEYS, check_targets


def test_every_target_from_the_plan_is_present():
    assert set(TARGET_KEYS) >= {
        "escr",
        "reference_validity",
        "numerical_accuracy",
        "contradicted_in_approved",
        "tool_success_rate",
        "valid_report_rate",
        "approval_gate_enforcement",
    }


def test_a_measurement_at_the_threshold_passes():
    report = check_targets({"escr": 95.0})
    assert next(r for r in report.results if r.key == "escr").outcome == "pass"


def test_a_measurement_below_the_threshold_fails():
    report = check_targets({"escr": 94.9})
    assert next(r for r in report.results if r.key == "escr").outcome == "fail"


def test_a_less_than_target_passes_at_zero():
    report = check_targets({"contradicted_in_approved": 0})
    assert (
        next(r for r in report.results if r.key == "contradicted_in_approved").outcome
        == "pass"
    )


def test_one_contradicted_claim_in_an_approved_report_fails():
    report = check_targets({"contradicted_in_approved": 1})
    assert report.failed
    assert report.failed[0].key == "contradicted_in_approved"


def test_an_unmeasured_target_is_not_a_pass():
    """An acceptance table must not assert things nobody checked."""
    report = check_targets({})
    assert report.passed == []
    assert len(report.not_measured) == len(TARGET_KEYS)
    assert report.all_measured_passed  # nothing failed, but nothing passed either


def test_all_measured_passed_is_false_when_anything_fails():
    report = check_targets({"escr": 50.0})
    assert not report.all_measured_passed


def test_the_report_states_that_these_are_project_goals_not_benchmarks():
    note = check_targets({}).to_dict()["note"]
    assert "not" in note and "AMLworld-published" in note


def test_the_report_counts_each_outcome():
    report = check_targets({"escr": 99.0, "reference_validity": 50.0})
    payload = report.to_dict()
    assert payload["passed"] == 1
    assert payload["failed"] == 1
    assert payload["not_measured"] == len(TARGET_KEYS) - 2
