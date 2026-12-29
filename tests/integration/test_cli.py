"""End-to-end CLI run over the fixture dataset."""

from pathlib import Path

import polars as pl
from typer.testing import CliRunner

from aml.cli import app

runner = CliRunner()


def test_full_pipeline_ingest_split_validate(raw_dir: Path, out_dir: Path):
    common = ["--dataset", "HI-Small", "--out", str(out_dir)]

    result = runner.invoke(app, ["ingest", "--raw", str(raw_dir), *common])
    assert result.exit_code == 0, result.output
    assert "5 rows" in result.output

    result = runner.invoke(app, ["split", *common])
    assert result.exit_code == 0, result.output
    splits = pl.read_parquet(out_dir / "HI-Small" / "splits.parquet")
    assert splits.height == 5
    assert (out_dir / "HI-Small" / "splits.json").exists()

    result = runner.invoke(app, ["validate", "--strict", *common])
    assert result.exit_code == 0, result.output
    assert "all checks passed" in result.output

    result = runner.invoke(app, ["profile", *common])
    assert result.exit_code == 0, result.output
    assert (out_dir / "HI-Small" / "profile.json").exists()


def test_validate_strict_exits_nonzero_on_a_leaked_label(raw_dir: Path, out_dir: Path):
    common = ["--dataset", "HI-Small", "--out", str(out_dir)]
    assert runner.invoke(app, ["ingest", "--raw", str(raw_dir), *common]).exit_code == 0

    tx_path = out_dir / "HI-Small" / "transactions.parquet"
    pl.read_parquet(tx_path).with_columns(
        is_laundering=pl.lit(0, dtype=pl.Int8)
    ).write_parquet(tx_path)

    result = runner.invoke(app, ["validate", "--strict", *common])
    assert result.exit_code == 1
    assert "FAIL" in result.output
