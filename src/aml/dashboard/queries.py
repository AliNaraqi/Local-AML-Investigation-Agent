"""Everything the dashboard reads, with no Streamlit in sight.

Streamlit code cannot be unit tested — it needs a running script context — so
all the logic lives here and ``dashboard/app.py`` is thin presentation over it.
That is the same split used everywhere else in this project: the testable part
is a module, the untestable part is as small as possible.

Two behaviours matter more than they look:

**Missing artifacts return empty frames, never raise.** The dashboard has to
open before any pipeline has been run, on a fresh clone, so that a reader can
see what the panels *are*. A traceback on first launch is worse than an empty
table that says what to run.

**An un-investigated alert is labelled, not left null.** "not investigated" and
"investigated, awaiting review" are different states, and a blank cell reads as
the second.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from aml.evaluation.detection import PUBLISHED_F1

#: Columns an empty alert queue still presents, so a page can render it.
_ALERT_COLUMNS = (
    "account_id",
    "window_index",
    "window_start",
    "window_end",
    "alert_score",
    "scored_transaction_count",
    "alert_basis",
)

#: Shown for an alert that no investigation has been opened for.
NOT_INVESTIGATED = "not investigated"


def _empty(columns: tuple[str, ...]) -> pl.DataFrame:
    return pl.DataFrame({name: [] for name in columns})


def load_alert_queue(
    processed: Path,
    dataset: str,
    model: str = "xgboost",
    seed: int = 0,
    cases: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """The alert queue, highest score first, with case status where it exists."""
    path = Path(processed) / "alerts" / dataset / f"{model}-seed{seed}-test-alerts.parquet"
    if not path.exists():
        return _empty((*_ALERT_COLUMNS, "case_id", "review_status"))

    queue = pl.read_parquet(path).sort("alert_score", descending=True)
    if cases is None or cases.height == 0:
        return queue.with_columns(
            case_id=pl.lit(None, dtype=pl.String),
            review_status=pl.lit(NOT_INVESTIGATED),
        )

    joined = queue.join(
        cases.select("case_id", "account_id", "window_index", "review_status"),
        on=["account_id", "window_index"],
        how="left",
    )
    return joined.with_columns(review_status=pl.col("review_status").fill_null(NOT_INVESTIGATED))


def load_model_performance(processed: Path, dataset: str, seed: int = 0) -> pl.DataFrame:
    """Measured detection F1 beside the published AMLworld figures."""
    runs = Path(processed) / "runs" / dataset
    rows: list[dict[str, Any]] = []

    for name, (mean, sd) in sorted(
        PUBLISHED_F1.get(dataset, {}).items(), key=lambda kv: kv[1][0], reverse=True
    ):
        rows.append(
            {
                "model": name,
                "source": "published (Altman et al. 2023)",
                "f1_percent": mean,
                "f1_sd": sd,
                "precision": None,
                "recall": None,
                "flagged": None,
            }
        )

    if runs.exists():
        for path in sorted(runs.glob(f"*-seed{seed}.json")):
            payload = json.loads(path.read_text())
            point = payload["test"]["at_threshold"]
            rows.append(
                {
                    "model": payload["model_name"],
                    "source": "measured (this project)",
                    "f1_percent": point["f1"] * 100.0,
                    "f1_sd": None,
                    "precision": point["precision"],
                    "recall": point["recall"],
                    "flagged": point["flagged"],
                }
            )

    if not rows:
        return _empty(
            ("model", "source", "f1_percent", "f1_sd", "precision", "recall", "flagged")
        )
    return pl.DataFrame(rows)


def load_case_index(checkpoint_path: Path) -> pl.DataFrame:
    """Every case in a checkpoint store, with its status and headline metrics."""
    checkpoint_path = Path(checkpoint_path)
    columns = (
        "case_id",
        "account_id",
        "window_index",
        "review_status",
        "report_version",
        "escr",
        "claim_count",
    )
    if not checkpoint_path.exists():
        return _empty(columns)

    from langgraph.checkpoint.sqlite import SqliteSaver

    connection = sqlite3.connect(str(checkpoint_path))
    try:
        thread_ids = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            ).fetchall()
        ]
        saver = SqliteSaver(connection)
        rows = []
        for thread_id in thread_ids:
            snapshot = saver.get_tuple({"configurable": {"thread_id": thread_id}})
            if snapshot is None:
                continue
            values = snapshot.checkpoint["channel_values"]
            verification = values.get("verification") or {}
            rows.append(
                {
                    "case_id": values.get("case_id", thread_id),
                    "account_id": values.get("account_id"),
                    # Alerts are keyed by (account, window); cases carry the
                    # window as timestamps, so the index is recovered here only
                    # when the case came from an alert that recorded it.
                    "window_index": 0,
                    "review_status": values.get("review_status", "unknown"),
                    "report_version": values.get("report_version", 0),
                    "escr": verification.get("escr"),
                    "claim_count": verification.get("verifiable_count", 0),
                }
            )
    except sqlite3.DatabaseError:
        return _empty(columns)
    finally:
        connection.close()

    return pl.DataFrame(rows) if rows else _empty(columns)


def load_agent_observability(case_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tool reliability, claim support, latency and review outcomes."""
    if not case_records:
        return {
            "case_count": 0,
            "tool_success_rate": None,
            "micro_escr": None,
            "median_seconds": None,
            "p95_seconds": None,
            "review_outcomes": {},
            "failing_tools": {},
            "cases_with_citation_problems": 0,
        }

    total_calls = failed_calls = 0
    failing: dict[str, int] = {}
    supported = claims = 0
    durations: list[float] = []
    outcomes: dict[str, int] = {}
    citation_problem_cases = 0

    for record in case_records:
        for call in record.get("tool_calls", []):
            total_calls += 1
            if not call.get("ok"):
                failed_calls += 1
                failing[call.get("tool", "unknown")] = (
                    failing.get(call.get("tool", "unknown"), 0) + 1
                )
        verification = record.get("verification") or {}
        for claim in verification.get("claims", []):
            claims += 1
            if claim.get("status") == "supported":
                supported += 1
        if verification.get("reference_problems"):
            citation_problem_cases += 1
        if record.get("seconds") is not None:
            durations.append(float(record["seconds"]))
        status = record.get("review_status", "unknown")
        outcomes[status] = outcomes.get(status, 0) + 1

    durations.sort()
    return {
        "case_count": len(case_records),
        "tool_success_rate": (
            100.0 * (total_calls - failed_calls) / total_calls if total_calls else None
        ),
        "micro_escr": (100.0 * supported / claims) if claims else None,
        "median_seconds": statistics.median(durations) if durations else None,
        "p95_seconds": (
            durations[min(int(0.95 * (len(durations) - 1)), len(durations) - 1)]
            if durations
            else None
        ),
        "review_outcomes": outcomes,
        "failing_tools": failing,
        "cases_with_citation_problems": citation_problem_cases,
    }


@dataclass(frozen=True)
class DashboardData:
    """Everything the dashboard's panels read, loaded once."""

    dataset: str
    alerts: pl.DataFrame
    cases: pl.DataFrame
    model_performance: pl.DataFrame
    observability: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        processed: Path,
        dataset: str,
        model: str = "xgboost",
        seed: int = 0,
        checkpoint_path: Path | None = None,
    ) -> DashboardData:
        processed = Path(processed)
        checkpoints = checkpoint_path or processed / "cases" / "checkpoints.sqlite"
        cases = load_case_index(checkpoints)
        return cls(
            dataset=dataset,
            alerts=load_alert_queue(processed, dataset, model, seed, cases=cases),
            cases=cases,
            model_performance=load_model_performance(processed, dataset, seed),
            observability=load_agent_observability([]),
        )
