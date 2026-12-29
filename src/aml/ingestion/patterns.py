"""Parse an AMLworld ``*_Patterns.txt`` into an evaluation-only table.

The file is a flat text log of laundering *attempts*::

    BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
    <transaction line>
    ...
    END LAUNDERING ATTEMPT - FAN-OUT

Each transaction line repeats a row that also appears in the main transaction
CSV, so the lines are joined back to ``transaction_id``.

These annotations reveal *which laundering typology* a transaction belongs to.
They are ground truth: the output is written under an ``evaluation/`` prefix and
must never be reachable from an MCP tool or an agent prompt (plan section 9).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from aml.datasets import get_dataset
from aml.ingestion.schema import TIMESTAMP_FORMAT
from aml.manifest import sha256_file, write_manifest

_BEGIN = "BEGIN LAUNDERING ATTEMPT - "
_END = "END LAUNDERING ATTEMPT - "
_FIELD_COUNT = 11

#: Columns that identify a transaction line uniquely enough to join on.
_JOIN_KEYS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
]


def _normalize_bank_id(raw: str) -> int:
    """Python-side twin of :func:`aml.ids.normalize_bank_id_expr`."""
    return int(raw.lstrip("0") or "0")


@dataclass(frozen=True)
class PatternLine:
    """One transaction line inside one laundering attempt."""

    line_index: int
    pattern_id: str
    pattern_type: str
    pattern_description: str | None
    timestamp: datetime
    from_bank: int
    from_account: str
    from_account_id: str
    to_bank: int
    to_account: str
    to_account_id: str
    amount_received: float
    receiving_currency: str
    amount_paid: float
    payment_currency: str
    payment_format: str


def _parse_header(line: str) -> tuple[str, str | None]:
    """Split ``FAN-OUT:  Max 16-degree Fan-Out`` into type and description.

    ``BIPARTITE`` blocks ship with no colon and therefore no description.
    """
    body = line[len(_BEGIN) :]
    pattern_type, _, description = body.partition(":")
    description = description.strip()
    return pattern_type.strip(), description or None


def _parse_transaction_line(
    line: str,
    line_index: int,
    pattern_id: str,
    pattern_type: str,
    description: str | None,
) -> PatternLine:
    fields = line.split(",")
    if len(fields) != _FIELD_COUNT:
        raise ValueError(
            f"pattern transaction line has {len(fields)} fields, expected {_FIELD_COUNT}: {line!r}"
        )
    (
        timestamp,
        from_bank,
        from_account,
        to_bank,
        to_account,
        amount_received,
        receiving_currency,
        amount_paid,
        payment_currency,
        payment_format,
        _is_laundering,
    ) = fields

    from_bank_id = _normalize_bank_id(from_bank)
    to_bank_id = _normalize_bank_id(to_bank)
    return PatternLine(
        line_index=line_index,
        pattern_id=pattern_id,
        pattern_type=pattern_type,
        pattern_description=description,
        timestamp=datetime.strptime(timestamp, TIMESTAMP_FORMAT),
        from_bank=from_bank_id,
        from_account=from_account,
        from_account_id=f"{from_bank_id}:{from_account}",
        to_bank=to_bank_id,
        to_account=to_account,
        to_account_id=f"{to_bank_id}:{to_account}",
        amount_received=float(amount_received),
        receiving_currency=receiving_currency,
        amount_paid=float(amount_paid),
        payment_currency=payment_currency,
        payment_format=payment_format,
    )


def parse_patterns_text(text: str) -> list[PatternLine]:
    """Parse the whole pattern file into flat rows, one per transaction line."""
    rows: list[PatternLine] = []
    attempt_index = 0
    pattern_type: str | None = None
    description: str | None = None
    pattern_id: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(_BEGIN):
            if pattern_type is not None:
                raise ValueError(f"unterminated attempt block before: {line!r}")
            pattern_type, description = _parse_header(line)
            pattern_id = f"P-{attempt_index:05d}"
            attempt_index += 1
        elif line.startswith(_END):
            if pattern_type is None:
                raise ValueError(f"END without a matching BEGIN: {line!r}")
            pattern_type = description = pattern_id = None
        else:
            if pattern_type is None or pattern_id is None:
                raise ValueError(f"transaction line outside an attempt block: {line!r}")
            rows.append(
                _parse_transaction_line(
                    line, len(rows), pattern_id, pattern_type, description
                )
            )

    if pattern_type is not None:
        raise ValueError("unterminated attempt block at end of file")
    return rows


@dataclass(frozen=True)
class PatternIngestReport:
    """What one pattern-file ingestion produced."""

    dataset: str
    source_path: str
    source_bytes: int
    source_sha256: str
    attempt_count: int
    line_count: int
    unmatched_count: int
    ambiguous_count: int
    pattern_type_counts: dict[str, int]
    patterns_path: str
    ingested_at: datetime


def _resolve_transaction_ids(rows: pl.DataFrame, transactions_path: Path) -> pl.DataFrame:
    """Attach ``transaction_id`` by joining pattern lines to the main table.

    The join keys are the transaction's own field values, which are not unique:
    the release contains genuinely distinct transactions with identical fields,
    and an attempt can legitimately list two of them.

    So occurrences are matched by *rank* instead of collapsed. Within one
    attempt, the n-th line carrying a given field tuple is matched to the n-th
    transaction carrying it, ordered by ``row_id``. Two attempts that each cite
    the same single transaction both resolve to it — overlapping typologies are
    real — while two identical lines inside one attempt resolve to two
    different transactions. Every source line survives either way; a line with
    no candidate left keeps a null ``transaction_id`` and is counted as
    unmatched rather than dropped.
    """
    candidates = (
        pl.scan_parquet(transactions_path)
        .select([*_JOIN_KEYS, "transaction_id", "row_id"])
        .with_columns(
            _occurrence=pl.col("row_id").rank("ordinal").over(_JOIN_KEYS) - 1,
            _candidate_count=pl.len().over(_JOIN_KEYS),
        )
        .collect()
    )
    ranked = rows.with_columns(
        _occurrence=pl.col("line_index").rank("ordinal").over("pattern_id", *_JOIN_KEYS) - 1
    )
    matched = ranked.join(candidates, on=[*_JOIN_KEYS, "_occurrence"], how="left")

    ambiguous = int((matched["_candidate_count"].fill_null(1) > 1).sum())
    return matched.drop("_occurrence", "_candidate_count").with_columns(
        _ambiguous=pl.lit(ambiguous, dtype=pl.UInt32)
    )


def ingest_patterns(
    raw_dir: Path,
    out_dir: Path,
    dataset: str = "HI-Small",
) -> PatternIngestReport:
    """Parse the pattern file and write it under ``evaluation/``."""
    release = get_dataset(dataset)
    txt_path = Path(raw_dir) / release.patterns_txt
    if not txt_path.exists():
        raise FileNotFoundError(f"patterns file not found: {txt_path}")

    rows = parse_patterns_text(txt_path.read_text())
    if not rows:
        raise ValueError(f"no laundering attempts parsed from {txt_path}")

    frame = pl.DataFrame([vars(r) for r in rows]).with_columns(
        timestamp=pl.col("timestamp").cast(pl.Datetime("us")),
        from_bank=pl.col("from_bank").cast(pl.UInt32),
        to_bank=pl.col("to_bank").cast(pl.UInt32),
    )

    transactions_path = Path(out_dir) / dataset / "transactions.parquet"
    ambiguous_count = 0
    if transactions_path.exists():
        frame = _resolve_transaction_ids(frame, transactions_path)
        ambiguous_count = int(frame["_ambiguous"][0])
        frame = frame.drop("_ambiguous")
        unmatched_count = int(frame["transaction_id"].null_count())
    else:
        frame = frame.with_columns(
            transaction_id=pl.lit(None, dtype=pl.String),
            row_id=pl.lit(None, dtype=pl.UInt32),
        )
        unmatched_count = frame.height

    frame = frame.sort("pattern_id", "line_index")

    eval_dir = Path(out_dir) / "evaluation" / dataset
    eval_dir.mkdir(parents=True, exist_ok=True)
    patterns_path = eval_dir / "laundering_patterns.parquet"
    frame.write_parquet(patterns_path, compression="zstd")

    type_counts = dict(
        frame.group_by("pattern_type")
        .agg(pl.col("pattern_id").n_unique().alias("n"))
        .sort("pattern_type")
        .iter_rows()
    )

    report = PatternIngestReport(
        dataset=dataset,
        source_path=str(txt_path),
        source_bytes=txt_path.stat().st_size,
        source_sha256=sha256_file(txt_path),
        attempt_count=frame["pattern_id"].n_unique(),
        line_count=frame.height,
        unmatched_count=unmatched_count,
        ambiguous_count=ambiguous_count,
        pattern_type_counts=type_counts,
        patterns_path=str(patterns_path),
        ingested_at=datetime.now(UTC),
    )
    write_manifest(report, eval_dir / "patterns_manifest.json")
    return report
