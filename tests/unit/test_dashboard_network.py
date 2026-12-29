"""Laying out a bounded counterparty graph."""

from aml.dashboard.network import layout_network

RESULT = {
    "nodes": ["A", "B", "C", "D"],
    "edges": [
        {
            "from_account_id": "A",
            "to_account_id": "B",
            "transaction_count": 3,
            "total_amount_paid": 900.0,
            "payment_currency": "US Dollar",
        },
        {
            "from_account_id": "C",
            "to_account_id": "A",
            "transaction_count": 1,
            "total_amount_paid": 50.0,
            "payment_currency": "Euro",
        },
    ],
    "truncated": False,
    "coverage": {"hops": 1, "max_nodes": 40},
}


def test_the_subject_account_sits_at_the_centre():
    layout = layout_network(RESULT, "A")
    subject = next(n for n in layout.nodes if n["is_subject"])
    assert subject["account_id"] == "A"
    assert (subject["x"], subject["y"]) == (0.0, 0.0)


def test_every_node_is_placed():
    layout = layout_network(RESULT, "A")
    assert {n["account_id"] for n in layout.nodes} == {"A", "B", "C", "D"}


def test_the_layout_is_deterministic():
    """Two renders of one case must draw the same picture."""
    first = layout_network(RESULT, "A")
    second = layout_network(RESULT, "A")
    assert first.nodes == second.nodes
    assert first.edges == second.edges


def test_edges_carry_their_endpoints_coordinates():
    layout = layout_network(RESULT, "A")
    edge = next(e for e in layout.edges if e["to_account_id"] == "B")
    assert (edge["x0"], edge["y0"]) == (0.0, 0.0)
    assert edge["x1"] != 0.0 or edge["y1"] != 0.0


def test_edges_keep_their_amounts_and_currency():
    """A graph that drops the currency invites adding across currencies."""
    layout = layout_network(RESULT, "A")
    edge = next(e for e in layout.edges if e["to_account_id"] == "B")
    assert edge["payment_currency"] == "US Dollar"
    assert edge["total_amount_paid"] == 900.0


def test_an_edge_to_an_unplaced_node_is_dropped_not_drawn_at_the_origin():
    result = {
        **RESULT,
        "edges": [*RESULT["edges"], {"from_account_id": "A", "to_account_id": "ZZZ"}],
    }
    layout = layout_network(result, "A")
    assert all(e["to_account_id"] != "ZZZ" for e in layout.edges)


def test_an_empty_network_is_empty_not_a_crash():
    layout = layout_network({"nodes": [], "edges": []}, "A")
    assert layout.is_empty
    assert layout.nodes == []


def test_the_caption_states_the_bounds():
    caption = layout_network(RESULT, "A").caption()
    assert "4 accounts" in caption
    assert "2 relationships" in caption
    assert "1 hop(s)" in caption


def test_a_truncated_network_says_so_loudly():
    """Plan section 9: absence from a bounded view is not evidence of absence."""
    layout = layout_network({**RESULT, "truncated": True}, "A")
    caption = layout.caption()
    assert "TRUNCATED" in caption
    assert "not evidence that no relationship exists" in caption


def test_coverage_bounds_travel_with_the_layout():
    layout = layout_network(RESULT, "A")
    assert layout.coverage["hops"] == 1
    assert layout.coverage["max_nodes"] == 40
