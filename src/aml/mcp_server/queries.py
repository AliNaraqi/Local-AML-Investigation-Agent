"""Deterministic, read-only, case-scoped evidence retrieval.

This is the only layer that touches investigation data, and it is deliberately
narrow. Four properties hold by construction rather than by convention:

**It cannot see ground truth.** Only the agent-visible Parquet files are
registered as views. The label and typology tables live in sibling directories
that no code path here names, so there is no query — well-formed or malicious —
that reaches them.

**There is no arbitrary SQL.** Every query is a fixed statement with bound
parameters. The class exposes no ``execute`` or ``query`` method, so a prompt
injection has no SQL surface to reach for.

**Every result is scoped to one case.** A :class:`CaseScope` carries the account
and the time window, and both are applied in the WHERE clause of every query.
The agent cannot widen its own scope by asking.

**Totals are computed here, never by the model.** Monetary sums are SQL
aggregates over an explicit list of transaction ids that is returned alongside
them, so any figure in a report can be re-derived. They are also computed *per
currency*: the release mixes 15 with no conversion table.

Truncation is always reported. A result silently cut to its limit is how an
agent concludes "this account made only two transactions" and writes it down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

#: Fields a real AML investigation would use that AMLworld simply does not
#: contain. Returned with every profile so the agent states the gap instead of
#: inventing an answer (plan section 9).
UNAVAILABLE_ACCOUNT_FIELDS = (
    "kyc_status",
    "beneficial_ownership",
    "account_opening_date",
    "customer_risk_rating",
    "expected_activity_profile",
    "occupation_or_business_purpose",
    "source_of_funds",
)

#: Hard ceiling on graph expansion, independent of any caller-supplied limit.
MAX_HOPS = 3


@dataclass(frozen=True)
class QueryLimits:
    """Caps applied to every retrieval."""

    max_rows: int = 500
    max_nodes: int = 200
    max_edges: int = 1_000
    timeout_seconds: float = 30.0


@dataclass(frozen=True)
class CaseScope:
    """What one investigation is permitted to see."""

    case_id: str
    account_id: str
    window_start: datetime
    window_end: datetime

    def as_parameters(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "account_id": self.account_id,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
        }


@dataclass(frozen=True)
class _Source:
    """One registered read-only view."""

    name: str
    filename: str
    required: bool = True
    columns: list[str] = field(default_factory=list)


_SOURCES = (
    _Source("transactions", "transactions.parquet"),
    _Source("accounts", "accounts.parquet"),
    _Source("features", "features.parquet", required=False),
)


class EvidenceQueries:
    """Read-only access to one ingested dataset, bounded by a case scope."""

    def __init__(self, dataset_dir: Path, limits: QueryLimits | None = None):
        self.dataset_dir = Path(dataset_dir)
        self.limits = limits or QueryLimits()
        self._connection = duckdb.connect(database=":memory:", read_only=False)
        self._sources: dict[str, str] = {}
        self._register()

    def _register(self) -> None:
        """Register exactly the agent-visible tables, and nothing else."""
        for source in _SOURCES:
            path = self.dataset_dir / source.filename
            if not path.exists():
                if source.required:
                    raise FileNotFoundError(f"{source.filename} not found in {self.dataset_dir}")
                continue
            # CREATE VIEW cannot take a bound parameter in DuckDB, so the path
            # is inlined. It is not an injection surface: it is built from this
            # class's own dataset_dir plus a hard-coded filename from _SOURCES,
            # never from a tool argument. The quote-escape is belt-and-braces
            # for a directory name that legitimately contains an apostrophe.
            literal = str(path).replace("'", "''")
            self._connection.execute(
                f"CREATE VIEW {source.name} AS SELECT * FROM read_parquet('{literal}')"  # noqa: S608
            )
            self._sources[source.name] = str(path)

    def registered_sources(self) -> list[str]:
        return sorted(self._sources)

    def columns_of(self, source: str) -> list[str]:
        if source not in self._sources:
            raise ValueError(f"unknown source {source!r}")
        return [
            row[0]
            for row in self._connection.execute(f"DESCRIBE {source}").fetchall()  # noqa: S608
        ]

    def _fetch(self, sql: str, parameters: list) -> list[dict]:
        cursor = self._connection.execute(sql, parameters)
        names = [c[0] for c in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def _effective(self, limits: QueryLimits | None) -> QueryLimits:
        return limits or self.limits

    # --- tools --------------------------------------------------------------

    def get_account_profile(self, scope: CaseScope) -> dict:
        """Available metadata for the case account, plus what is missing."""
        rows = self._fetch(
            "SELECT account_id, bank_id, bank_name, account_number, entity_id, entity_name "
            "FROM accounts WHERE account_id = ?",
            [scope.account_id],
        )
        if not rows:
            return {
                "account_id": scope.account_id,
                "found": False,
                "note": "account is not present in the account registry for this dataset",
                "unavailable_fields": list(UNAVAILABLE_ACCOUNT_FIELDS),
            }
        return {**rows[0], "found": True, "unavailable_fields": list(UNAVAILABLE_ACCOUNT_FIELDS)}

    def get_transactions(
        self, scope: CaseScope, limits: QueryLimits | None = None
    ) -> dict:
        """Transactions involving the case account inside the case window."""
        effective = self._effective(limits)
        where = (
            "(from_account_id = ? OR to_account_id = ?) "
            "AND timestamp >= ? AND timestamp < ?"
        )
        bindings = [
            scope.account_id,
            scope.account_id,
            scope.window_start,
            scope.window_end,
        ]
        total = self._fetch(
            f"SELECT COUNT(*) AS n FROM transactions WHERE {where}",  # noqa: S608
            bindings,
        )[0]["n"]
        rows = self._fetch(
            "SELECT transaction_id, timestamp, from_account_id, to_account_id, "
            "amount_paid, payment_currency, amount_received, receiving_currency, "
            "payment_format, is_self_transfer, is_cross_currency "
            f"FROM transactions WHERE {where} ORDER BY timestamp, row_id LIMIT ?",  # noqa: S608
            [*bindings, effective.max_rows],
        )
        return {
            "rows": rows,
            "total_matching": int(total),
            "truncated": int(total) > len(rows),
            "coverage": scope.as_parameters(),
        }

    def get_transaction_summary(self, scope: CaseScope) -> dict:
        """Deterministic counts and per-currency totals for the case window.

        The model never computes these. The transaction ids behind them are
        returned so any cited figure can be re-derived from the records.
        """
        where = (
            "(from_account_id = ? OR to_account_id = ?) "
            "AND timestamp >= ? AND timestamp < ?"
        )
        bindings = [
            scope.account_id,
            scope.account_id,
            scope.window_start,
            scope.window_end,
        ]
        overall = self._fetch(
            "SELECT COUNT(*) AS transaction_count, "
            "SUM(CASE WHEN from_account_id = ? THEN 1 ELSE 0 END) AS sent_count, "
            "SUM(CASE WHEN to_account_id = ? THEN 1 ELSE 0 END) AS received_count, "
            "SUM(CASE WHEN from_account_id = ? AND to_account_id = ? THEN 1 ELSE 0 END) "
            "  AS self_transfer_count, "
            "MIN(timestamp) AS first_transaction, MAX(timestamp) AS last_transaction "
            f"FROM transactions WHERE {where}",  # noqa: S608
            [
                scope.account_id,
                scope.account_id,
                scope.account_id,
                scope.account_id,
                *bindings,
            ],
        )[0]

        by_currency = self._fetch(
            "SELECT currency, "
            "SUM(sent) AS sent_amount, SUM(received) AS received_amount, "
            "SUM(sent) + SUM(received) AS total_amount, COUNT(*) AS transaction_count "
            "FROM ("
            "  SELECT payment_currency AS currency, amount_paid AS sent, 0 AS received "
            "  FROM transactions WHERE from_account_id = ? AND timestamp >= ? AND timestamp < ? "  # noqa: S608
            "  UNION ALL "
            "  SELECT receiving_currency AS currency, 0 AS sent, amount_received AS received "
            "  FROM transactions WHERE to_account_id = ? AND timestamp >= ? AND timestamp < ?"  # noqa: S608
            ") GROUP BY currency ORDER BY total_amount DESC",
            [
                scope.account_id,
                scope.window_start,
                scope.window_end,
                scope.account_id,
                scope.window_start,
                scope.window_end,
            ],
        )

        ids = [
            row["transaction_id"]
            for row in self._fetch(
                f"SELECT transaction_id FROM transactions WHERE {where} "  # noqa: S608
                "ORDER BY timestamp, row_id",
                bindings,
            )
        ]
        return {
            "transaction_count": int(overall["transaction_count"] or 0),
            "sent_count": int(overall["sent_count"] or 0),
            "received_count": int(overall["received_count"] or 0),
            # Counted once in transaction_count but on both sides, so without
            # this the side counts appear not to add up and a report drawn from
            # them reads as arithmetically broken.
            "self_transfer_count": int(overall["self_transfer_count"] or 0),
            "first_transaction": overall["first_transaction"],
            "last_transaction": overall["last_transaction"],
            "by_currency": by_currency,
            "transaction_ids": ids,
            "coverage": scope.as_parameters(),
            "note": (
                "Amounts are reported per currency. This dataset mixes 15 currencies "
                "with no conversion table, so cross-currency totals are not defined. "
                "sent_count and received_count overlap by self_transfer_count: a "
                "transaction with this account on both sides is counted once in "
                "transaction_count and on both sides, so "
                "sent + received - self_transfers = transaction_count."
            ),
        }

    def get_counterparties(
        self, scope: CaseScope, limits: QueryLimits | None = None
    ) -> dict:
        """Accounts the case account transacted with, inside the window."""
        effective = self._effective(limits)
        rows = self._fetch(
            "SELECT counterparty_id, direction, COUNT(*) AS transaction_count, "
            "MIN(timestamp) AS first_seen, MAX(timestamp) AS last_seen "
            "FROM ("
            "  SELECT to_account_id AS counterparty_id, 'outgoing' AS direction, timestamp "
            "  FROM transactions WHERE from_account_id = ? "
            "    AND timestamp >= ? AND timestamp < ? "
            "  UNION ALL "
            "  SELECT from_account_id AS counterparty_id, 'incoming' AS direction, timestamp "
            "  FROM transactions WHERE to_account_id = ? "
            "    AND timestamp >= ? AND timestamp < ?"
            ") GROUP BY counterparty_id, direction "
            "ORDER BY transaction_count DESC, counterparty_id LIMIT ?",
            [
                scope.account_id,
                scope.window_start,
                scope.window_end,
                scope.account_id,
                scope.window_start,
                scope.window_end,
                effective.max_rows,
            ],
        )
        return {
            "rows": rows,
            "truncated": len(rows) >= effective.max_rows,
            "coverage": scope.as_parameters(),
        }

    def get_account_network(
        self, scope: CaseScope, hops: int = 1, limits: QueryLimits | None = None
    ) -> dict:
        """A bounded transaction subgraph around the case account.

        Expansion is bounded three ways — hops, node count and the case window —
        because an unbounded neighbourhood on a 515k-account graph is both a
        denial-of-service risk and useless as evidence.
        """
        if hops < 1 or hops > MAX_HOPS:
            raise ValueError(f"hop count must be between 1 and {MAX_HOPS}, got {hops}")
        effective = self._effective(limits)

        frontier = {scope.account_id}
        nodes = {scope.account_id}
        edges: list[dict] = []
        truncated = False

        for _ in range(hops):
            if not frontier or len(nodes) >= effective.max_nodes:
                truncated = truncated or len(nodes) >= effective.max_nodes
                break
            placeholders = ", ".join("?" for _ in frontier)
            new_edges = self._fetch(
                "SELECT from_account_id, to_account_id, COUNT(*) AS transaction_count, "
                "SUM(amount_paid) AS total_amount_paid, payment_currency "
                "FROM transactions "
                f"WHERE (from_account_id IN ({placeholders}) "  # noqa: S608
                f"   OR to_account_id IN ({placeholders})) "  # noqa: S608
                "  AND timestamp >= ? AND timestamp < ? "
                "GROUP BY from_account_id, to_account_id, payment_currency "
                "ORDER BY transaction_count DESC LIMIT ?",
                [
                    *frontier,
                    *frontier,
                    scope.window_start,
                    scope.window_end,
                    effective.max_edges,
                ],
            )
            discovered: set[str] = set()
            for edge in new_edges:
                for side in (edge["from_account_id"], edge["to_account_id"]):
                    if side not in nodes:
                        if len(nodes) >= effective.max_nodes:
                            truncated = True
                            continue
                        nodes.add(side)
                        discovered.add(side)
                edges.append(edge)
            frontier = discovered

        return {
            "nodes": sorted(nodes)[: effective.max_nodes],
            "edges": edges[: effective.max_edges],
            "truncated": truncated or len(edges) >= effective.max_edges,
            "coverage": {
                **scope.as_parameters(),
                "hops": hops,
                "max_nodes": effective.max_nodes,
                "max_edges": effective.max_edges,
            },
        }

    def transaction_is_in_scope(self, scope: CaseScope, transaction_id: str) -> bool:
        """Whether a transaction belongs to this case's account and window.

        Checked before any per-transaction retrieval. Without it, a transaction
        id is a way to read arbitrary rows: ids are predictable
        (``HI-Small-04737309``), so guessing one would otherwise escape the
        scope that every other query enforces.
        """
        rows = self._fetch(
            "SELECT 1 FROM transactions WHERE transaction_id = ? "
            "AND (from_account_id = ? OR to_account_id = ?) "
            "AND timestamp >= ? AND timestamp < ?",
            [
                transaction_id,
                scope.account_id,
                scope.account_id,
                scope.window_start,
                scope.window_end,
            ],
        )
        return bool(rows)

    def get_feature_row(self, scope: CaseScope, transaction_id: str) -> dict:
        """The stored feature row for one in-scope transaction."""
        if "features" not in self._sources:
            raise FileNotFoundError(
                "features.parquet is not available; run `aml features` before "
                "requesting model explanations"
            )
        if not self.transaction_is_in_scope(scope, transaction_id):
            raise PermissionError(
                f"transaction {transaction_id} is not within case {scope.case_id}: "
                "it does not involve the case account inside the investigation window"
            )
        rows = self._fetch(
            "SELECT * FROM features WHERE transaction_id = ?", [transaction_id]
        )
        if not rows:
            raise KeyError(f"no feature row for transaction {transaction_id}")
        return rows[0]

    def analyze_behavior(self, scope: CaseScope) -> dict:
        """Compare activity inside the window with activity before it.

        States explicitly when no prior history exists. The small releases span
        17.7 days, so a short baseline is the normal case, not an edge case, and
        an agent that is not told will describe an absent baseline as "normal".
        """
        window = self._fetch(
            "SELECT COUNT(*) AS transaction_count, "
            "COUNT(DISTINCT CASE WHEN from_account_id = ? THEN to_account_id "
            "                    ELSE from_account_id END) AS counterparty_count "
            "FROM transactions WHERE (from_account_id = ? OR to_account_id = ?) "
            "AND timestamp >= ? AND timestamp < ?",
            [
                scope.account_id,
                scope.account_id,
                scope.account_id,
                scope.window_start,
                scope.window_end,
            ],
        )[0]
        prior = self._fetch(
            "SELECT COUNT(*) AS transaction_count, "
            "COUNT(DISTINCT CASE WHEN from_account_id = ? THEN to_account_id "
            "                    ELSE from_account_id END) AS counterparty_count, "
            "MIN(timestamp) AS first_transaction "
            "FROM transactions WHERE (from_account_id = ? OR to_account_id = ?) "
            "AND timestamp < ?",
            [scope.account_id, scope.account_id, scope.account_id, scope.window_start],
        )[0]

        prior_count = int(prior["transaction_count"] or 0)
        comparable = prior_count > 0
        return {
            "window": {
                "transaction_count": int(window["transaction_count"] or 0),
                "counterparty_count": int(window["counterparty_count"] or 0),
            },
            "prior": {
                "transaction_count": prior_count,
                "counterparty_count": int(prior["counterparty_count"] or 0),
                "first_transaction": prior["first_transaction"],
            },
            "comparable": comparable,
            "reason": (
                None
                if comparable
                else "no transactions recorded for this account before the "
                "investigation window, so no behavioural baseline exists"
            ),
            "coverage": scope.as_parameters(),
        }
