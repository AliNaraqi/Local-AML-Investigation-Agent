#!/usr/bin/env python
"""Prove the pipeline runs with outbound network access disabled.

Plan section 7 asks for exactly this test. Rather than requiring a firewall
rule, this blocks outbound sockets inside the process and then runs the whole
pipeline over the demo release. Anything that tries to reach the network fails
loudly instead of silently succeeding on a machine that happens to be online.

Local sockets stay open: Ollama and the MCP stdio transport are local services,
and blocking them would test the wrong thing.
"""

from __future__ import annotations

import socket
import sys
import tempfile
from pathlib import Path

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", ""}


class OutboundBlocked(RuntimeError):
    """Raised when something tries to leave the machine."""


def _block_outbound() -> None:
    """Replace socket.connect with one that refuses non-local addresses."""
    original = socket.socket.connect

    def guarded(self, address):  # type: ignore[no-untyped-def]
        host = address[0] if isinstance(address, tuple) else ""
        if str(host) not in _ALLOWED_HOSTS:
            raise OutboundBlocked(
                f"outbound connection to {host} attempted; this pipeline must run "
                "with no network access"
            )
        return original(self, address)

    socket.socket.connect = guarded  # type: ignore[method-assign]


def main() -> int:
    _block_outbound()

    from aml.demo import generate_demo_release
    from aml.detection.alerts import aggregate_account_scores
    from aml.features.build import build_features
    from aml.ingestion.accounts import ingest_accounts
    from aml.ingestion.patterns import ingest_patterns
    from aml.ingestion.transactions import ingest_transactions
    from aml.splits import assign_splits, compute_split_boundaries
    from aml.validate import run_validations

    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        raw = generate_demo_release(root / "raw", transactions=3_000, accounts=150)
        out = root / "processed"

        print("ingest ...", flush=True)
        transactions = ingest_transactions(raw, out, dataset="HI-Small")
        ingest_accounts(raw, out, dataset="HI-Small")
        ingest_patterns(raw, out, dataset="HI-Small")
        print(f"  {transactions.row_count:,} rows, {transactions.positive_count} labelled")

        dataset_dir = out / "HI-Small"
        print("features ...", flush=True)
        features = build_features(dataset_dir)
        print(f"  {len(features.feature_names)} features")

        print("validate ...", flush=True)
        report = run_validations(dataset_dir, strict=True)
        print(f"  {len(report.checks)} checks passed")

        print("split, train, alerts ...", flush=True)
        import polars as pl

        from aml.detection.dataset import learn_categories, load_split
        from aml.detection.train import train_one

        frame = pl.read_parquet(dataset_dir / "transactions.parquet")
        boundaries = compute_split_boundaries(frame)
        assign_splits(frame.select("transaction_id", "timestamp"), boundaries).select(
            "transaction_id", "split"
        ).write_parquet(dataset_dir / "splits.parquet")

        categories = learn_categories(dataset_dir)
        splits = {
            name: load_split(dataset_dir, name, categories=categories)
            for name in ("train", "validation", "test")
        }
        run, scores, _model = train_one(dataset_dir, "lightgbm", seed=0, splits=splits)
        print(f"  test F1 {run.test['at_threshold']['f1']:.4f}")

        scored = pl.DataFrame(
            {"transaction_id": splits["test"].transaction_ids, "score": scores["test"]}
        ).join(
            pl.read_parquet(dataset_dir / "transactions.parquet").select(
                "transaction_id", "timestamp", "from_account_id", "to_account_id"
            ),
            on="transaction_id",
        )
        alerts = aggregate_account_scores(scored, window_days=7)
        print(f"  {alerts.height:,} account-windows aggregated")

    print("\nOK: the full pipeline ran with outbound network access blocked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
