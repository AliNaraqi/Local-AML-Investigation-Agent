"""Pattern-annotation parsing. These labels are evaluation-only."""

from pathlib import Path

import polars as pl
import pytest

from aml.ingestion.patterns import ingest_patterns, parse_patterns_text
from tests.conftest import PATTERNS_TXT


def test_parses_attempt_blocks_with_type_and_description():
    rows = parse_patterns_text(PATTERNS_TXT)
    assert [r.pattern_type for r in rows] == ["FAN-OUT", "FAN-OUT", "CYCLE"]
    assert rows[0].pattern_description == "Max 16-degree Fan-Out"
    assert rows[2].pattern_description == "Max 10 hops"


def test_assigns_a_distinct_id_per_attempt_block():
    rows = parse_patterns_text(PATTERNS_TXT)
    assert rows[0].pattern_id == rows[1].pattern_id
    assert rows[0].pattern_id != rows[2].pattern_id


def test_keeps_transaction_fields_for_joining_back():
    rows = parse_patterns_text(PATTERNS_TXT)
    first = rows[0]
    assert first.from_account_id == "21174:800737690"
    assert first.to_account_id == "12:80011F990"
    assert first.amount_paid == 2848.96
    assert first.payment_currency == "Euro"
    assert first.timestamp.isoformat() == "2022-09-01T00:06:00"


def test_rejects_a_block_that_never_closes():
    with pytest.raises(ValueError, match="unterminated"):
        parse_patterns_text(
            "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops\n"
            "2022/09/01 00:06,021174,800737690,012,80011F990,1.0,Euro,1.0,Euro,ACH,1\n"
        )


def test_writes_patterns_under_the_evaluation_prefix(raw_dir: Path, out_dir: Path):
    """Pattern annotations must never land beside agent-visible tables."""
    report = ingest_patterns(raw_dir, out_dir, dataset="HI-Small")
    written = Path(report.patterns_path)
    assert written.exists()
    assert "evaluation" in written.parts
    assert not (out_dir / "HI-Small" / "patterns.parquet").exists()


def test_written_rows_resolve_to_transaction_ids(raw_dir: Path, out_dir: Path):
    """A pattern line is only useful if it points at a real transaction."""
    from aml.ingestion.transactions import ingest_transactions

    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    report = ingest_patterns(raw_dir, out_dir, dataset="HI-Small")

    df = pl.read_parquet(report.patterns_path)
    assert df.height == 3
    assert report.unmatched_count == 0
    assert df["transaction_id"].null_count() == 0
    # The shared line appears in both attempts and resolves to the same transaction.
    shared = df.filter(pl.col("pattern_type") == "CYCLE")["transaction_id"].to_list()
    fanout = df.filter(pl.col("pattern_type") == "FAN-OUT")["transaction_id"].to_list()
    assert shared[0] in fanout


def test_reports_unmatched_lines_rather_than_dropping_them(
    raw_dir: Path, out_dir: Path
):
    """A pattern line with no matching transaction is a data-integrity finding."""
    from aml.ingestion.transactions import ingest_transactions

    (raw_dir / "HI-Small_Patterns.txt").write_text(
        "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops\n"
        "2022/09/09 11:11,099999,8FFFFFFFF,012,80011F990,1.0,Euro,1.0,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
    )
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    report = ingest_patterns(raw_dir, out_dir, dataset="HI-Small")

    assert report.unmatched_count == 1
    df = pl.read_parquet(report.patterns_path)
    assert df.height == 1
    assert df["transaction_id"].null_count() == 1


def test_handles_a_header_with_no_description():
    """Real BIPARTITE blocks ship as a bare header with no colon."""
    rows = parse_patterns_text(
        "BEGIN LAUNDERING ATTEMPT - BIPARTITE\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,1.0,Euro,1.0,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - BIPARTITE\n"
    )
    assert len(rows) == 1
    assert rows[0].pattern_type == "BIPARTITE"
    assert rows[0].pattern_description is None


def test_rejects_a_transaction_line_outside_any_block():
    with pytest.raises(ValueError, match="outside"):
        parse_patterns_text(
            "2022/09/01 00:06,021174,800737690,012,80011F990,1.0,Euro,1.0,Euro,ACH,1\n"
        )


def test_two_identical_lines_in_one_attempt_are_both_kept(raw_dir: Path, out_dir: Path):
    """Review finding 5: de-duplicating by field tuple collapsed genuinely
    distinct pattern lines, under-reporting line_count and silently dropping a
    real positive's typology.
    """
    from aml.ingestion.transactions import ingest_transactions

    (raw_dir / "HI-Small_Trans.csv").write_text(
        "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
        "Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,1.00,Euro,1.00,Euro,ACH,1\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,1.00,Euro,1.00,Euro,ACH,1\n"
    )
    (raw_dir / "HI-Small_Patterns.txt").write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,1.00,Euro,1.00,Euro,ACH,1\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,1.00,Euro,1.00,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n"
    )
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    report = ingest_patterns(raw_dir, out_dir, dataset="HI-Small")

    assert report.line_count == 2
    df = pl.read_parquet(report.patterns_path)
    assert df.height == 2
    # Two source lines, two distinct transactions, one each.
    assert df["transaction_id"].n_unique() == 2
    assert report.unmatched_count == 0


def test_line_count_always_matches_the_source_file(raw_dir: Path, out_dir: Path):
    from aml.ingestion.transactions import ingest_transactions

    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    report = ingest_patterns(raw_dir, out_dir, dataset="HI-Small")
    source_lines = sum(
        1
        for line in (raw_dir / "HI-Small_Patterns.txt").read_text().splitlines()
        if line.strip() and not line.startswith(("BEGIN LAUNDERING", "END LAUNDERING"))
    )
    assert report.line_count == source_lines
