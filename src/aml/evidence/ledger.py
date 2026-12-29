"""The evidence ledger.

Every tool result an investigation touches is written here before it can be
cited. A finding in a report points at an ``evidence_id``; verification later
resolves that id back to the exact parameters, the exact result, and the
dataset version it came from. Without that chain, "evidence-grounded" is a
claim about the prose rather than a property of the system.

Four things the ledger guarantees:

- **Case scoping is enforced here**, not by the model behaving well. Reading an
  id belonging to another case raises, so a prompt injection cannot widen the
  investigation's reach by asking nicely.
- **Records are immutable.** Frozen dataclasses, insert-only table, no update
  path. A verifier that re-reads evidence gets what the tool actually returned.
- **Failures are recorded as failures.** A tool that errored writes an error
  record with an empty result. The alternative — no record at all — invites
  the agent to describe what it *expected* the tool to return.
- **Content is hashed.** The hash covers tool, source, parameters and result,
  so identical queries hash identically and any later edit is detectable.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id      TEXT PRIMARY KEY,
    case_id          TEXT NOT NULL,
    sequence         INTEGER NOT NULL,
    tool             TEXT NOT NULL,
    source           TEXT NOT NULL,
    parameters       TEXT NOT NULL,
    result           TEXT NOT NULL,
    transaction_ids  TEXT NOT NULL,
    dataset_version  TEXT,
    as_of            TEXT,
    retrieved_at     TEXT NOT NULL,
    evidence_hash    TEXT NOT NULL,
    error            TEXT,
    UNIQUE (case_id, sequence)
);
CREATE INDEX IF NOT EXISTS evidence_by_case ON evidence (case_id, sequence);
"""


@dataclass(frozen=True)
class EvidenceRecord:
    """One retrieval, exactly as it happened."""

    evidence_id: str
    case_id: str
    sequence: int
    tool: str
    source: str
    parameters: dict[str, Any]
    result: dict[str, Any]
    retrieved_at: str
    evidence_hash: str
    transaction_ids: list[str] = field(default_factory=list)
    dataset_version: str | None = None
    as_of: str | None = None
    error: str | None = None

    @property
    def is_error(self) -> bool:
        return self.error is not None


def _canonical(payload: Any) -> str:
    """Stable JSON for hashing: sorted keys, no incidental whitespace."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_evidence_hash(
    tool: str, source: str, parameters: dict, result: dict, error: str | None = None
) -> str:
    """Hash the content of a retrieval, excluding its id and timestamp.

    Id and time are deliberately outside the hash so that two identical queries
    hash identically — which is what makes a duplicate retrieval recognisable.
    """
    material = _canonical(
        {
            "tool": tool,
            "source": source,
            "parameters": parameters,
            "result": result,
            "error": error,
        }
    )
    return hashlib.sha256(material.encode()).hexdigest()


class EvidenceLedger:
    """Append-only, case-scoped store of tool results."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _next_sequence(self, connection: sqlite3.Connection, case_id: str) -> int:
        row = connection.execute(
            "SELECT COALESCE(MAX(sequence), 0) AS n FROM evidence WHERE case_id = ?",
            (case_id,),
        ).fetchone()
        return int(row["n"]) + 1

    def _insert(
        self,
        case_id: str,
        tool: str,
        source: str,
        parameters: dict,
        result: dict,
        transaction_ids: list[str] | None,
        dataset_version: str | None,
        as_of: datetime | str | None,
        error: str | None,
    ) -> EvidenceRecord:
        transaction_ids = list(transaction_ids or [])
        as_of_text = as_of.isoformat() if isinstance(as_of, datetime) else as_of

        with self._connect() as connection:
            sequence = self._next_sequence(connection, case_id)
            record = EvidenceRecord(
                evidence_id=f"{case_id}-E-{sequence:03d}",
                case_id=case_id,
                sequence=sequence,
                tool=tool,
                source=source,
                parameters=parameters,
                result=result,
                transaction_ids=transaction_ids,
                dataset_version=dataset_version,
                as_of=as_of_text,
                retrieved_at=datetime.now(UTC).isoformat(),
                evidence_hash=compute_evidence_hash(tool, source, parameters, result, error),
                error=error,
            )
            connection.execute(
                "INSERT INTO evidence (evidence_id, case_id, sequence, tool, source, "
                "parameters, result, transaction_ids, dataset_version, as_of, retrieved_at, "
                "evidence_hash, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.evidence_id,
                    record.case_id,
                    record.sequence,
                    record.tool,
                    record.source,
                    _canonical(record.parameters),
                    _canonical(record.result),
                    _canonical(record.transaction_ids),
                    record.dataset_version,
                    record.as_of,
                    record.retrieved_at,
                    record.evidence_hash,
                    record.error,
                ),
            )
        return record

    def record(
        self,
        case_id: str,
        tool: str,
        source: str,
        parameters: dict,
        result: dict,
        transaction_ids: list[str] | None = None,
        dataset_version: str | None = None,
        as_of: datetime | str | None = None,
    ) -> EvidenceRecord:
        """Record a successful retrieval and return its citable record."""
        return self._insert(
            case_id, tool, source, parameters, result, transaction_ids,
            dataset_version, as_of, None,
        )

    def record_error(
        self,
        case_id: str,
        tool: str,
        source: str,
        parameters: dict,
        error: str,
        dataset_version: str | None = None,
        as_of: datetime | str | None = None,
    ) -> EvidenceRecord:
        """Record a failed retrieval. The result stays empty by construction."""
        return self._insert(
            case_id, tool, source, parameters, {}, [], dataset_version, as_of, error,
        )

    @staticmethod
    def _to_record(row: sqlite3.Row) -> EvidenceRecord:
        return EvidenceRecord(
            evidence_id=row["evidence_id"],
            case_id=row["case_id"],
            sequence=row["sequence"],
            tool=row["tool"],
            source=row["source"],
            parameters=json.loads(row["parameters"]),
            result=json.loads(row["result"]),
            transaction_ids=json.loads(row["transaction_ids"]),
            dataset_version=row["dataset_version"],
            as_of=row["as_of"],
            retrieved_at=row["retrieved_at"],
            evidence_hash=row["evidence_hash"],
            error=row["error"],
        )

    def get(self, evidence_id: str, case_id: str | None = None) -> EvidenceRecord:
        """Retrieve one record, optionally asserting it belongs to ``case_id``.

        Passing ``case_id`` is how a tool enforces scoping: an id from another
        investigation raises rather than returning data the case may not see.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM evidence WHERE evidence_id = ?", (evidence_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"no evidence with id {evidence_id}")
        if case_id is not None and row["case_id"] != case_id:
            raise PermissionError(
                f"evidence {evidence_id} belongs to case {row['case_id']}, not {case_id}"
            )
        return self._to_record(row)

    def list_for_case(self, case_id: str) -> list[EvidenceRecord]:
        """Every record for one case, in retrieval order."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM evidence WHERE case_id = ? ORDER BY sequence", (case_id,)
            ).fetchall()
        return [self._to_record(row) for row in rows]
