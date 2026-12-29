"""Validation checks run after ingestion.

Every check is a cheap lazy query against the written Parquet. They are
assertions about the *artifacts*, not about the loader, so they still catch a
table that something later in the pipeline corrupted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from aml import paths
from aml.ingestion.schema import TRANSACTION_SCHEMA

#: Substrings that mark a column as ground truth. This is a backstop for the
#: feature table, whose column set grows as features are added and so cannot be
#: an exact allowlist. It is deliberately broad, and deliberately NOT the only
#: defence: the transaction table is checked against an exact schema instead,
#: because any denylist can be defeated by a name nobody thought of.
_LABEL_MARKERS = (
    "launder",
    "label",
    "pattern",
    "typology",
    "illicit",
    "sar",
    "suspicious",
    "fraud",
    "ground_truth",
    "target",
    "y_true",
    "is_positive",
)

#: Filenames under the dataset directory that would mean ground truth has been
#: written where agent-visible code can walk to it.
_GROUND_TRUTH_FILE_MARKERS = ("label", "launder", "pattern", "typology")

#: Cap on identifiers quoted in a failure detail, so a report stays readable
#: when a check fails on millions of rows.
_MAX_EXAMPLES = 5


class ValidationError(RuntimeError):
    """Raised in strict mode when any check fails."""


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    dataset_dir: str
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        lines = [f"{'PASS' if c.passed else 'FAIL'}  {c.name}: {c.detail}" for c in self.checks]
        return "\n".join(lines)


def _examples(values: list) -> str:
    shown = [str(v) for v in values[:_MAX_EXAMPLES]]
    suffix = ", ..." if len(values) > _MAX_EXAMPLES else ""
    return ", ".join(shown) + suffix


def _check_no_label_columns(tx: pl.LazyFrame) -> Check:
    offenders = [
        c
        for c in tx.collect_schema().names()
        if any(marker in c.lower() for marker in _LABEL_MARKERS)
    ]
    return Check(
        "no_label_columns_in_transactions",
        not offenders,
        "no ground-truth columns present"
        if not offenders
        else f"label columns leaked into the agent-visible table: {_examples(offenders)}",
    )


def _check_expected_schema(tx: pl.LazyFrame) -> Check:
    """Exact-match the transaction schema.

    An allowlist rather than a denylist: an extra column fails whatever it is
    called, so ground truth cannot arrive under a name no marker anticipated.
    """
    actual = tx.collect_schema()
    missing = [f"missing {c}" for c in TRANSACTION_SCHEMA if c not in actual.names()]
    unexpected = [f"unexpected column {c!r}" for c in actual.names() if c not in TRANSACTION_SCHEMA]
    wrong = [
        f"{c}: expected {TRANSACTION_SCHEMA[c]}, got {actual[c]}"
        for c in TRANSACTION_SCHEMA
        if c in actual.names() and actual[c] != TRANSACTION_SCHEMA[c]
    ]
    problems = [*missing, *unexpected, *wrong]
    return Check(
        "transaction_schema",
        not problems,
        "schema matches TRANSACTION_SCHEMA exactly"
        if not problems
        else "; ".join(problems),
    )


def _check_no_label_columns_in_features(features: pl.LazyFrame) -> Check:
    offenders = [
        c
        for c in features.collect_schema().names()
        if any(marker in c.lower() for marker in _LABEL_MARKERS)
    ]
    return Check(
        "no_label_columns_in_features",
        not offenders,
        "no ground-truth columns present"
        if not offenders
        else f"label columns leaked into the feature table: {_examples(offenders)}",
    )


def _check_no_ground_truth_files(dataset_dir: Path) -> Check:
    offenders = [
        str(path.relative_to(dataset_dir))
        for path in dataset_dir.rglob("*")
        if path.is_file()
        and any(marker in path.name.lower() for marker in _GROUND_TRUTH_FILE_MARKERS)
    ]
    return Check(
        "no_ground_truth_files_in_dataset_dir",
        not offenders,
        "no ground-truth files beside the agent-visible tables"
        if not offenders
        else f"ground-truth files inside the dataset directory: {_examples(offenders)}",
    )


def _check_unique_transaction_ids(tx: pl.LazyFrame) -> Check:
    stats = tx.select(
        n=pl.len(), unique=pl.col("transaction_id").n_unique()
    ).collect()
    n, unique = int(stats["n"].item()), int(stats["unique"].item())
    return Check(
        "unique_transaction_ids",
        n == unique,
        f"{n} rows, {unique} distinct ids"
        + ("" if n == unique else f" — {n - unique} duplicates"),
    )


def _check_no_nulls(tx: pl.LazyFrame) -> Check:
    required = [c for c in TRANSACTION_SCHEMA if c in tx.collect_schema().names()]
    nulls = tx.select([pl.col(c).null_count().alias(c) for c in required]).collect()
    offenders = [f"{c}={int(nulls[c].item())}" for c in required if int(nulls[c].item()) > 0]
    return Check(
        "no_nulls_in_required_columns",
        not offenders,
        "no nulls" if not offenders else f"null values present: {_examples(offenders)}",
    )


def _check_chronological(tx: pl.LazyFrame) -> Check:
    stamps = tx.select("timestamp").collect()["timestamp"]
    ordered = stamps.is_sorted()
    return Check(
        "chronological_order",
        ordered,
        "timestamps are non-decreasing"
        if ordered
        else "transactions are not sorted by timestamp; point-in-time features would be wrong",
    )


def _check_amounts_non_negative(tx: pl.LazyFrame) -> Check:
    bad = int(
        tx.select(
            ((pl.col("amount_paid") < 0) | (pl.col("amount_received") < 0)).sum()
        )
        .collect()
        .item()
    )
    return Check(
        "non_negative_amounts",
        bad == 0,
        "all amounts >= 0" if bad == 0 else f"{bad} rows with a negative amount",
    )


def _check_accounts_cover_transactions(tx: pl.LazyFrame, accounts: pl.LazyFrame) -> Check:
    known = accounts.select("account_id")
    used = pl.concat(
        [
            tx.select(account_id=pl.col("from_account_id")),
            tx.select(account_id=pl.col("to_account_id")),
        ]
    ).unique()
    missing = used.join(known, on="account_id", how="anti").collect()["account_id"].to_list()
    return Check(
        "accounts_cover_transactions",
        not missing,
        "every transacting account is in the account registry"
        if not missing
        else f"{len(missing)} account ids absent from accounts.parquet: {_examples(missing)}",
    )


def _check_unique_account_ids(accounts: pl.LazyFrame) -> Check:
    stats = accounts.select(n=pl.len(), unique=pl.col("account_id").n_unique()).collect()
    n, unique = int(stats["n"].item()), int(stats["unique"].item())
    return Check(
        "unique_account_ids",
        n == unique,
        f"{n} accounts, {unique} distinct ids"
        + ("" if n == unique else f" — {n - unique} duplicates"),
    )


def _check_labels_align(tx: pl.LazyFrame, labels: pl.LazyFrame) -> Check:
    orphans = labels.join(tx.select("transaction_id"), on="transaction_id", how="anti")
    unlabeled = tx.select("transaction_id").join(
        labels.select("transaction_id"), on="transaction_id", how="anti"
    )
    n_orphans = int(orphans.select(pl.len()).collect().item())
    n_unlabeled = int(unlabeled.select(pl.len()).collect().item())
    ok = n_orphans == 0 and n_unlabeled == 0
    return Check(
        "labels_align_one_to_one",
        ok,
        "every transaction has exactly one label"
        if ok
        else f"{n_orphans} labels without a transaction, "
        f"{n_unlabeled} transactions without a label",
    )


def run_validations(dataset_dir: Path, strict: bool = False) -> ValidationReport:
    """Run every check against an ingested dataset directory."""
    dataset_dir = Path(dataset_dir)
    tx_path = dataset_dir / "transactions.parquet"
    if not tx_path.exists():
        raise FileNotFoundError(f"no transactions.parquet under {dataset_dir}")

    tx = pl.scan_parquet(tx_path)
    checks = [
        _check_no_label_columns(tx),
        _check_expected_schema(tx),
        _check_no_ground_truth_files(dataset_dir),
        _check_unique_transaction_ids(tx),
        _check_no_nulls(tx),
        _check_chronological(tx),
        _check_amounts_non_negative(tx),
    ]

    features_path = dataset_dir / "features.parquet"
    if features_path.exists():
        checks.append(_check_no_label_columns_in_features(pl.scan_parquet(features_path)))

    accounts_path = dataset_dir / "accounts.parquet"
    if accounts_path.exists():
        accounts = pl.scan_parquet(accounts_path)
        checks.append(_check_unique_account_ids(accounts))
        checks.append(_check_accounts_cover_transactions(tx, accounts))

    labels_file = paths.labels_path(dataset_dir)
    if labels_file.exists():
        checks.append(_check_labels_align(tx, pl.scan_parquet(labels_file)))

    report = ValidationReport(dataset_dir=str(dataset_dir), checks=checks)
    if strict and not report.passed:
        names = ", ".join(c.name for c in report.failures)
        raise ValidationError(f"validation failed: {names}\n{report.summary()}")
    return report
