"""Local investigation guidance."""

import pytest

from aml.mcp_server.policy import POLICY_TOPICS, all_policies, get_policy


def test_every_policy_is_retrievable_by_topic():
    for topic in POLICY_TOPICS:
        assert get_policy(topic).topic == topic


def test_policies_are_versioned():
    assert all(p.version for p in all_policies())
    assert len({p.version for p in all_policies()}) == 1


def test_an_unknown_topic_lists_what_is_available():
    with pytest.raises(KeyError, match="alert_handling"):
        get_policy("how_to_freeze_an_account")


def test_guidance_covers_the_project_s_stated_constraints():
    """These are the constraints the plan's limitations table commits to."""
    topics = set(POLICY_TOPICS)
    assert {"currency", "missing_information", "behavioural_baselines", "escalation"} <= topics


def test_the_escalation_policy_forbids_the_agent_deciding():
    body = get_policy("escalation").body.lower()
    for forbidden in ("approve", "regulatory report", "restrict", "criminal intent"):
        assert forbidden in body
