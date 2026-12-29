"""Provenance records for every ingested artifact.

The raw CSVs are not version-controlled (tens of GB), so the manifest is the
only record tying a Parquet table back to the exact bytes it came from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

#: 8 MiB: large enough that hashing a 17 GB CSV is I/O bound, small enough to
#: stay far inside a 16 GB machine's memory budget.
_HASH_CHUNK_BYTES = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Stream a file through SHA-256 without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TransactionIngestReport:
    """What one transaction-file ingestion produced."""

    dataset: str
    source_path: str
    source_bytes: int
    source_sha256: str
    row_count: int
    positive_count: int
    timestamp_min: datetime
    timestamp_max: datetime
    transactions_path: str
    labels_path: str
    ingested_at: datetime

    @property
    def positive_rate(self) -> float:
        return self.positive_count / self.row_count if self.row_count else 0.0


@dataclass(frozen=True)
class AccountIngestReport:
    """What one accounts-file ingestion produced."""

    dataset: str
    source_path: str
    source_bytes: int
    source_sha256: str
    row_count: int
    distinct_account_numbers: int
    bank_count: int
    entity_count: int
    accounts_path: str
    ingested_at: datetime


def _encode(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_manifest(
    report: Any, path: Path, exclude: tuple[str, ...] = ()
) -> Path:
    """Write a report beside its Parquet output as readable JSON.

    ``exclude`` drops fields before writing, which is how a manifest placed in
    the agent-visible dataset directory omits label-derived figures.
    """
    if not is_dataclass(report):
        raise TypeError("report must be a dataclass")
    payload = {k: v for k, v in asdict(report).items() if k not in exclude}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_encode) + "\n")
    return path
