"""The investigation state."""

from aml.agent.state import (
    DEFAULT_GATHER_ROUNDS,
    DEFAULT_TOOL_BUDGET,
    InvestigationState,
    new_state,
)


def _state() -> InvestigationState:
    return new_state(
        case_id="CASE-001",
        account_id="1244:800A79350",
        window_start="2022-09-08T00:00:00",
        window_end="2022-09-15T00:00:00",
        alert_score=0.9999,
        model_name="xgboost",
        triggering_transaction_ids=["HI-Small-03766997"],
    )


def test_a_new_state_starts_in_progress_with_no_reviewer_decision():
    state = _state()
    assert state["review_status"] == "in_progress"
    assert state["reviewer_decision"] is None
    assert state["reviewed_at"] is None


def test_provenance_is_captured_at_intake():
    state = _state()
    assert state["case_id"] == "CASE-001"
    assert state["account_id"] == "1244:800A79350"
    assert state["alert_score"] == 0.9999
    assert state["model_name"] == "xgboost"
    assert state["triggering_transaction_ids"] == ["HI-Small-03766997"]


def test_as_of_defaults_to_the_window_end():
    """Every retrieval is as of the end of the investigation window."""
    state = _state()
    assert state["as_of"] == state["window_end"]


def test_budgets_start_at_their_defaults():
    state = _state()
    assert state["tool_budget"] == DEFAULT_TOOL_BUDGET
    assert state["gather_rounds_remaining"] == DEFAULT_GATHER_ROUNDS
    assert state["revisions_remaining"] > 0


def test_the_honesty_fields_exist_from_the_start():
    """Somewhere to record ignorance, so the model does not have to invent it."""
    state = _state()
    for field in ("missing_information", "alternative_explanations", "unresolved_claims"):
        assert field in state
        assert state[field] == []


def test_evidence_and_tool_calls_accumulate_rather_than_replace():
    """Looping back to Gather must not erase what was already tried."""
    from typing import get_type_hints

    hints = get_type_hints(InvestigationState, include_extras=True)
    for field in ("tool_calls", "evidence_ids", "errors"):
        assert "Annotated" in str(hints[field]), field
        assert "add" in str(hints[field]), field


def test_the_thread_id_matches_the_case_id():
    """Resuming after review needs the same thread id the interrupt paused on."""
    state = _state()
    assert state["thread_id"] == state["case_id"]
