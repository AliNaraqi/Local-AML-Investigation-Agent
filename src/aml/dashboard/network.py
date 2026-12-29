"""Laying out a bounded counterparty graph for display.

The subgraph comes from the MCP ``get_account_network`` tool, already bounded by
hops, node count and the case window. This module only *positions* it — it never
widens it, and it never fetches anything.

The layout is deterministic (a seeded spring-free radial placement) so the same
case draws the same picture twice. An animated force layout that settles
differently each render makes two screenshots of one case look like two cases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class NetworkLayout:
    """Positioned nodes and edges, ready for a scatter plot."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    coverage: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.nodes

    def caption(self) -> str:
        """What the picture does and does not show."""
        base = f"{len(self.nodes)} accounts, {len(self.edges)} relationships"
        hops = self.coverage.get("hops")
        if hops:
            base += f", {hops} hop(s) from the subject account"
        if self.truncated:
            base += (
                " — TRUNCATED at the node or edge cap. A counterparty absent from "
                "this view is not evidence that no relationship exists."
            )
        return base


def layout_network(
    result: dict[str, Any], subject_account: str, radius: float = 1.0
) -> NetworkLayout:
    """Place the subject at the centre and its counterparties around it.

    Radial rather than force-directed: with one subject and its neighbours, a
    radial layout says exactly what the data says — distance from centre is hop
    count — and does so identically on every render.
    """
    node_ids = list(result.get("nodes", []))
    if not node_ids:
        return NetworkLayout(
            truncated=bool(result.get("truncated")), coverage=result.get("coverage", {})
        )

    others = sorted(n for n in node_ids if n != subject_account)
    positions: dict[str, tuple[float, float]] = {subject_account: (0.0, 0.0)}
    for index, account in enumerate(others):
        angle = 2 * math.pi * index / max(len(others), 1)
        positions[account] = (radius * math.cos(angle), radius * math.sin(angle))

    nodes = [
        {
            "account_id": account,
            "x": positions[account][0],
            "y": positions[account][1],
            "is_subject": account == subject_account,
        }
        for account in [subject_account, *others]
        if account in positions
    ]

    edges = []
    for edge in result.get("edges", []):
        source, target = edge.get("from_account_id"), edge.get("to_account_id")
        if source not in positions or target not in positions:
            continue
        edges.append(
            {
                "from_account_id": source,
                "to_account_id": target,
                "x0": positions[source][0],
                "y0": positions[source][1],
                "x1": positions[target][0],
                "y1": positions[target][1],
                "transaction_count": edge.get("transaction_count"),
                "total_amount_paid": edge.get("total_amount_paid"),
                "payment_currency": edge.get("payment_currency"),
            }
        )

    return NetworkLayout(
        nodes=nodes,
        edges=edges,
        truncated=bool(result.get("truncated")),
        coverage=result.get("coverage", {}),
    )
