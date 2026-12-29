"""The ablation configuration set."""

import pytest

from aml.evaluation.ablation import (
    ABLATION_KEYS,
    ABLATIONS,
    comparability_note,
    get_ablation,
    report_only_ablations,
)


def test_every_rung_from_the_plan_is_present():
    assert set(ABLATION_KEYS) == {
        "rule_template",
        "ml_template",
        "ml_llm_fixed",
        "ml_agent",
        "full",
    }


def test_each_rung_records_the_question_it_answers():
    """An ablation table without its questions is uninterpretable."""
    for config in ABLATIONS:
        assert config.question.endswith("?")
        assert len(config.question) > 15


def test_the_rungs_change_exactly_one_thing_at_a_time():
    """Otherwise a difference cannot be attributed to any single capability."""
    ordered = [
        get_ablation(key)
        for key in ("rule_template", "ml_template", "ml_llm_fixed", "ml_agent", "full")
    ]
    # strict=False: consecutive pairs, so the second sequence is shorter by one.
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        differences = [
            field
            for field in ("detection", "generation", "retrieval", "verification")
            if getattr(earlier, field) != getattr(later, field)
        ]
        assert len(differences) == 1, (earlier.key, later.key, differences)


def test_the_rule_baseline_is_flagged_as_changing_detection():
    assert get_ablation("rule_template").changes_detection
    assert not get_ablation("full").changes_detection


def test_report_only_rungs_share_a_case_set():
    keys = {c.key for c in report_only_ablations()}
    assert "rule_template" not in keys
    assert {"ml_template", "ml_llm_fixed", "ml_agent", "full"} == keys


def test_a_table_of_report_only_rungs_is_declared_comparable():
    note = comparability_note(report_only_ablations())
    assert "share one fixed case set" in note


def test_mixing_in_a_detection_change_is_declared_not_comparable():
    note = comparability_note(ABLATIONS)
    assert "not comparable" in note
    assert "rule_template" in note


def test_only_the_full_rung_has_verification():
    with_verification = [c.key for c in ABLATIONS if c.verification != "none"]
    assert with_verification == ["full"]


def test_an_unknown_rung_is_refused():
    with pytest.raises(ValueError, match="rule_template"):
        get_ablation("magic")


def test_configs_serialise_with_their_comparability_flag():
    payload = get_ablation("full").to_dict()
    assert payload["changes_detection"] is False
    assert payload["question"]
