"""Command line entry points for the data pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from rich.console import Console
from rich.table import Table

from aml import paths
from aml.datasets import DATASETS
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.patterns import ingest_patterns
from aml.ingestion.transactions import ingest_transactions
from aml.splits import assign_splits, compute_split_boundaries
from aml.validate import run_validations

app = typer.Typer(add_completion=False, help="Local AML Investigation Agent pipeline.")
console = Console()

DatasetOpt = Annotated[str, typer.Option("--dataset", "-d", help="AMLworld release name.")]


@app.command("datasets")
def list_datasets() -> None:
    """List known releases and whether their raw files are present."""
    table = Table("dataset", "transactions", "accounts", "patterns")
    for name, release in DATASETS.items():
        present = [
            "yes" if (paths.raw_dir() / f).exists() else "-"
            for f in (release.transactions_csv, release.accounts_csv, release.patterns_txt)
        ]
        table.add_row(name, *present)
    console.print(table)


@app.command("ingest")
def ingest(
    dataset: DatasetOpt = "HI-Small",
    raw: Annotated[Path | None, typer.Option(help="Raw CSV directory.")] = None,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
    skip_patterns: Annotated[bool, typer.Option(help="Skip pattern annotations.")] = False,
) -> None:
    """Convert one release's CSVs to label-isolated Parquet."""
    raw_path = raw or paths.raw_dir()
    out_path = out or paths.processed_dir()

    console.print(f"[bold]transactions[/bold] <- {raw_path}")
    tx_report = ingest_transactions(raw_path, out_path, dataset=dataset)
    console.print(
        f"  {tx_report.row_count:,} rows · {tx_report.positive_count:,} labeled laundering "
        f"({tx_report.positive_rate:.4%}) · "
        f"{tx_report.timestamp_min:%Y-%m-%d} .. {tx_report.timestamp_max:%Y-%m-%d}"
    )

    console.print("[bold]accounts[/bold]")
    acct_report = ingest_accounts(raw_path, out_path, dataset=dataset)
    console.print(
        f"  {acct_report.row_count:,} accounts · {acct_report.bank_count:,} banks · "
        f"{acct_report.entity_count:,} entities"
    )

    if not skip_patterns:
        console.print("[bold]pattern annotations[/bold] (evaluation-only)")
        pat_report = ingest_patterns(raw_path, out_path, dataset=dataset)
        console.print(
            f"  {pat_report.attempt_count:,} attempts · {pat_report.line_count:,} lines · "
            f"{pat_report.unmatched_count:,} unmatched · {pat_report.ambiguous_count:,} ambiguous"
        )


@app.command("split")
def split(
    dataset: DatasetOpt = "HI-Small",
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> None:
    """Compute and persist chronological split boundaries."""
    dataset_dir = (out or paths.processed_dir()) / dataset
    tx = pl.scan_parquet(dataset_dir / "transactions.parquet")

    boundaries = compute_split_boundaries(tx, train_fraction, validation_fraction)
    assigned = assign_splits(tx.select("transaction_id", "timestamp"), boundaries)
    assigned.select("transaction_id", "split").write_parquet(
        dataset_dir / "splits.parquet", compression="zstd"
    )

    counts = dict(assigned.group_by("split").len().iter_rows())
    total = assigned.height
    payload = {
        **boundaries.to_dict(),
        "counts": counts,
        "realised_fractions": {k: round(v / total, 6) for k, v in counts.items()},
    }
    (dataset_dir / "splits.json").write_text(json.dumps(payload, indent=2) + "\n")

    table = Table("split", "rows", "share")
    for name in ("train", "validation", "test"):
        n = counts.get(name, 0)
        table.add_row(name, f"{n:,}", f"{n / total:.2%}")
    console.print(table)
    console.print(
        f"train <= {boundaries.train_end} · validation <= {boundaries.validation_end}"
    )


@app.command("features")
def features(
    dataset: DatasetOpt = "HI-Small",
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Build the strictly point-in-time feature table."""
    from aml.features.build import build_features

    dataset_dir = (out or paths.processed_dir()) / dataset
    report = build_features(dataset_dir)
    console.print(
        f"  {report.row_count:,} rows · {len(report.feature_names)} features -> "
        f"{report.features_path}"
    )


@app.command("validate")
def validate(
    dataset: DatasetOpt = "HI-Small",
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
    strict: Annotated[bool, typer.Option(help="Exit non-zero on any failure.")] = False,
) -> None:
    """Run the post-ingestion validation checks."""
    dataset_dir = (out or paths.processed_dir()) / dataset
    report = run_validations(dataset_dir, strict=False)

    table = Table("check", "result", "detail")
    for check in report.checks:
        table.add_row(
            check.name,
            "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]",
            check.detail,
        )
    console.print(table)

    if not report.passed:
        console.print(f"[red]{len(report.failures)} check(s) failed[/red]")
        if strict:
            raise typer.Exit(code=1)
    else:
        console.print("[green]all checks passed[/green]")


@app.command("manifest")
def manifest(
    dataset: DatasetOpt = "HI-Small",
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Print the provenance manifests for an ingested release."""
    dataset_dir = (out or paths.processed_dir()) / dataset
    for name in ("transactions_manifest.json", "accounts_manifest.json"):
        path = dataset_dir / name
        if path.exists():
            console.print(f"[bold]{name}[/bold]")
            console.print_json(path.read_text())


@app.command("train")
def train(
    dataset: DatasetOpt = "HI-Small",
    models: Annotated[str, typer.Option(help="Comma-separated model names.")] = "all",
    seed: int = 0,
    objective: Annotated[str, typer.Option(help="f1 or recall_at_precision.")] = "f1",
    min_precision: float = 0.0,
    max_flagged: Annotated[int | None, typer.Option(help="Cap on flagged rows.")] = None,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
    mlflow_dir: Annotated[Path | None, typer.Option(help="Local MLflow store.")] = None,
) -> None:
    """Train and evaluate detection models: fit on train, threshold on validation."""
    from aml.detection.dataset import learn_categories, load_split
    from aml.detection.explain import save_model
    from aml.detection.models import MODEL_NAMES
    from aml.detection.train import log_to_mlflow, train_one, write_run

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    names = list(MODEL_NAMES) if models == "all" else [m.strip() for m in models.split(",")]

    console.print("[bold]loading splits[/bold]")
    categories = learn_categories(dataset_dir)
    splits = {
        name: load_split(dataset_dir, name, categories=categories)
        for name in ("train", "validation", "test")
    }
    for name, ds in splits.items():
        console.print(
            f"  {name:<11} {ds.n_rows:>9,} rows · {ds.positive_count:>5,} positives "
            f"({ds.positive_rate:.4%})"
        )

    runs = []
    for name in names:
        console.print(f"[bold]{name}[/bold]")
        run, scores, fitted = train_one(
            dataset_dir,
            name,
            seed=seed,
            objective=objective,
            min_precision=min_precision,
            max_flagged=max_flagged,
            splits=splits,
        )
        runs.append(run)
        write_run(run, dataset_dir.parent / "runs" / dataset)

        scores_dir = dataset_dir.parent / "scores" / dataset
        scores_dir.mkdir(parents=True, exist_ok=True)
        for split_name, split_scores in scores.items():
            pl.DataFrame(
                {
                    "transaction_id": splits[split_name].transaction_ids,
                    "score": split_scores,
                }
            ).write_parquet(
                scores_dir / f"{name}-seed{seed}-{split_name}.parquet", compression="zstd"
            )

        save_model(
            fitted,
            processed / "models",
            dataset=dataset,
            seed=seed,
            feature_names=splits["train"].feature_names,
            categories=categories,
        )
        logged = log_to_mlflow(run, mlflow_dir or paths.PROJECT_ROOT / "mlruns")
        test_point = run.test["at_threshold"]
        console.print(
            f"  fit {run.fit_seconds:.1f}s · threshold {run.threshold:.6f} · "
            f"test F1 {test_point['f1']:.4f} "
            f"(P {test_point['precision']:.4f} / R {test_point['recall']:.4f}) · "
            f"AP {run.test['average_precision']:.4f} · ROC-AUC {run.test['roc_auc']:.4f}"
            + (f" · mlflow {logged.run_id[:8]}" if logged.logged else "")
        )
        if not logged.logged:
            console.print(f"  [yellow]not logged to MLflow:[/yellow] {logged.error}")

    table = Table("model", "test F1", "precision", "recall", "AP", "ROC-AUC", "flagged")
    for run in sorted(runs, key=lambda r: r.test["at_threshold"]["f1"], reverse=True):
        point = run.test["at_threshold"]
        table.add_row(
            run.model_name,
            f"{point['f1']:.4f}",
            f"{point['precision']:.4f}",
            f"{point['recall']:.4f}",
            f"{run.test['average_precision']:.4f}",
            f"{run.test['roc_auc']:.4f}",
            f"{point['flagged']:,}",
        )
    console.print(table)
    console.print(
        "[dim]Transaction-level, test split, threshold chosen on validation. "
        "Account-level figures are separate — see `aml alerts`.[/dim]"
    )


@app.command("alerts")
def alerts(
    dataset: DatasetOpt = "HI-Small",
    model: Annotated[str, typer.Option(help="Model whose scores to aggregate.")] = "xgboost",
    seed: int = 0,
    window_days: int = 7,
    top_k: int = 3,
    max_alerts_per_day: Annotated[
        float | None, typer.Option(help="Analyst capacity cap.")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Aggregate transaction scores into account alerts and evaluate them."""
    from aml.detection.account_eval import evaluate_account_alerts, write_account_evaluation
    from aml.detection.alerts import generate_alerts

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    scores_dir = processed / "scores" / dataset

    transactions = pl.scan_parquet(dataset_dir / "transactions.parquet").select(
        "transaction_id", "timestamp", "from_account_id", "to_account_id"
    )
    labels = pl.read_parquet(paths.labels_path(dataset_dir))

    scored = {}
    for split_name in ("validation", "test"):
        path = scores_dir / f"{model}-seed{seed}-{split_name}.parquet"
        if not path.exists():
            raise typer.BadParameter(f"no scores at {path}; run `aml train` first")
        scored[split_name] = (
            pl.scan_parquet(path).join(transactions, on="transaction_id", how="inner").collect()
        )

    evaluation = evaluate_account_alerts(
        scored["validation"],
        scored["test"],
        labels,
        window_days=window_days,
        top_k=top_k,
        max_alerts_per_day=max_alerts_per_day,
    )

    table = Table("split", "precision", "recall", "F1", "alerts", "alerts/day", "windows")
    for split_name in ("validation", "test"):
        point = evaluation.validation if split_name == "validation" else evaluation.test
        m = point["metrics"]
        table.add_row(
            split_name,
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['flagged']:,}",
            f"{point['alerts_per_day']:.1f}",
            f"{point['account_windows']:,}",
        )
    console.print(table)
    console.print(
        f"aggregation [bold]{evaluation.selected_aggregation}[/bold] at threshold "
        f"{evaluation.selected_threshold:.6f}, {window_days}-day windows "
        "(both chosen on validation)"
    )
    console.print(
        "[dim]Account-level figures. Not comparable with transaction-level F1 or with the "
        "published AMLworld benchmark — a different population and a different question.[/dim]"
    )

    alert_frame = generate_alerts(
        scored["test"],
        threshold=evaluation.selected_threshold,
        window_days=window_days,
        score_column=evaluation.selected_aggregation,
        top_k=top_k,
    )
    alerts_dir = processed / "alerts" / dataset
    alerts_dir.mkdir(parents=True, exist_ok=True)
    alert_path = alerts_dir / f"{model}-seed{seed}-test-alerts.parquet"
    alert_frame.write_parquet(alert_path, compression="zstd")
    write_account_evaluation(evaluation, alerts_dir / f"{model}-seed{seed}-evaluation.json")
    console.print(f"{alert_frame.height:,} test alerts -> {alert_path}")


@app.command("explain")
def explain(
    transaction_id: Annotated[str, typer.Argument(help="Transaction to explain.")],
    dataset: DatasetOpt = "HI-Small",
    model: Annotated[str, typer.Option(help="Model to explain with.")] = "xgboost",
    seed: int = 0,
    top_n: int = 10,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Show why one transaction scored as it did (exact SHAP, tree models only)."""
    from aml.detection.dataset import learn_categories, load_split
    from aml.detection.explain import explain_rows, load_model

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset

    split_of = dict(
        pl.scan_parquet(dataset_dir / "splits.parquet")
        .filter(pl.col("transaction_id") == transaction_id)
        .collect()
        .iter_rows()
    )
    if transaction_id not in split_of:
        raise typer.BadParameter(f"{transaction_id} is not in {dataset}")

    loaded = load_model(processed / "models" / f"{dataset}-{model}-seed{seed}.joblib")
    data = load_split(
        dataset_dir, split_of[transaction_id], categories=learn_categories(dataset_dir)
    )
    row_index = data.transaction_ids.index(transaction_id)

    score = float(loaded.predict_scores(data.X[row_index : row_index + 1])[0])
    explanation = explain_rows(
        loaded, data.X[row_index : row_index + 1], data.feature_names, top_n=top_n
    )[0]

    console.print(
        f"[bold]{transaction_id}[/bold] · split {split_of[transaction_id]} · "
        f"{model} score {score:.6f} (log-odds {explanation.margin:.4f}, "
        f"baseline {explanation.base_value:.4f})"
    )
    table = Table("feature", "value", "SHAP", "effect")
    for c in explanation.contributions:
        table.add_row(c.feature, c.describe_value(), f"{c.value:+.4f}", c.direction)
    console.print(table)
    console.print(
        "[dim]A high score is a prioritisation signal, not evidence of criminal intent.[/dim]"
    )


@app.command("serve")
def serve(
    case_id: Annotated[str, typer.Option(help="Case identifier.")],
    account_id: Annotated[str, typer.Option(help="Account under investigation.")],
    window_start: Annotated[str, typer.Option(help="ISO timestamp, inclusive.")],
    window_end: Annotated[str, typer.Option(help="ISO timestamp, exclusive.")],
    dataset: DatasetOpt = "HI-Small",
    model: Annotated[str, typer.Option(help="Model for explanations.")] = "xgboost",
    seed: int = 0,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
    evidence_db: Annotated[Path | None, typer.Option(help="Evidence ledger path.")] = None,
) -> None:
    """Run the read-only MCP evidence server on stdio for one case."""
    from datetime import datetime as _datetime

    from aml.evidence.ledger import EvidenceLedger
    from aml.mcp_server.server import build_server
    from aml.mcp_server.service import CaseRegistration, InvestigationService

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    service = InvestigationService(
        dataset_dir,
        EvidenceLedger(evidence_db or processed / "cases" / "evidence.sqlite"),
        dataset_version=dataset,
        model_path=processed / "models" / f"{dataset}-{model}-seed{seed}.joblib",
    )
    service.register_case(
        CaseRegistration(
            case_id=case_id,
            account_id=account_id,
            window_start=_datetime.fromisoformat(window_start),
            window_end=_datetime.fromisoformat(window_end),
        )
    )
    # stdout is the MCP transport, so nothing may be printed to it.
    build_server(service).run(transport="stdio")


@app.command("investigate")
def investigate(
    dataset: DatasetOpt = "HI-Small",
    case_id: Annotated[
        str | None, typer.Option(help="Case id; defaults to the alert rank.")
    ] = None,
    rank: Annotated[int, typer.Option(help="Which alert to investigate, by score.")] = 0,
    model: Annotated[str, typer.Option(help="Detection model whose alerts to use.")] = "xgboost",
    seed: int = 0,
    llm: Annotated[str, typer.Option(help="Local Ollama model.")] = "llama3.1:8b",
    decision: Annotated[
        str | None, typer.Option(help="Resume a paused case: approve/reject/request_revision.")
    ] = None,
    note: Annotated[str | None, typer.Option(help="Reviewer note.")] = None,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Investigate one account alert, pausing for human review."""
    from langgraph.types import Command

    from aml.agent.llm import OllamaLLM
    from aml.agent.nodes import InvestigationNodes
    from aml.agent.state import new_state
    from aml.agent.toolset import ServiceToolset
    from aml.agent.workflow import compile_workflow
    from aml.evidence.ledger import EvidenceLedger
    from aml.mcp_server.service import CaseRegistration, InvestigationService

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    alerts = pl.read_parquet(
        processed / "alerts" / dataset / f"{model}-seed{seed}-test-alerts.parquet"
    ).sort("alert_score", descending=True)
    if rank >= alerts.height:
        raise typer.BadParameter(f"only {alerts.height} alerts exist")
    alert = alerts.row(rank, named=True)
    case = case_id or f"CASE-{rank:04d}"

    cases_dir = processed / "cases"
    service = InvestigationService(
        dataset_dir,
        EvidenceLedger(cases_dir / "evidence.sqlite"),
        dataset_version=dataset,
        model_path=processed / "models" / f"{dataset}-{model}-seed{seed}.joblib",
    )
    service.register_case(
        CaseRegistration(
            case_id=case,
            account_id=alert["account_id"],
            window_start=alert["window_start"],
            window_end=alert["window_end"],
            alert_score=alert["alert_score"],
            model_name=model,
            triggering_transaction_ids=tuple(alert["transaction_ids"]),
        )
    )
    nodes = InvestigationNodes(OllamaLLM(model=llm), ServiceToolset(service), service.ledger)
    graph, close = compile_workflow(nodes, cases_dir / "checkpoints.sqlite")
    config = {"configurable": {"thread_id": case}}

    try:
        if decision:
            payload = {"decision": decision, "note": note} if note else decision
            result = graph.invoke(Command(resume=payload), config)
        else:
            console.print(
                f"[bold]{case}[/bold] · account {alert['account_id']} · "
                f"score {alert['alert_score']:.6f} · "
                f"{alert['window_start']:%Y-%m-%d} .. {alert['window_end']:%Y-%m-%d}"
            )
            result = graph.invoke(
                new_state(
                    case_id=case,
                    account_id=alert["account_id"],
                    window_start=alert["window_start"].isoformat(),
                    window_end=alert["window_end"].isoformat(),
                    alert_score=float(alert["alert_score"]),
                    model_name=model,
                    alert_basis=alert["alert_basis"],
                    triggering_transaction_ids=list(alert["transaction_ids"]),
                    dataset_version=dataset,
                ),
                config,
            )
    finally:
        close()

    state = result
    console.print(f"status: [bold]{state.get('review_status')}[/bold]")
    if state.get("errors"):
        for err in state["errors"]:
            console.print(f"  [yellow]note:[/yellow] {err}")

    report = state.get("draft_report") or {}
    if report:
        console.print(f"\n[bold]{report.get('executive_summary', '')}[/bold]\n")
        table = Table("kind", "statement", "evidence")
        for finding in report.get("findings", []):
            table.add_row(
                finding["kind"], finding["statement"][:90], ", ".join(finding["evidence_ids"])
            )
        if report.get("findings"):
            console.print(table)
        for heading, key in (
            ("Alternative explanations", "alternative_explanations"),
            ("Limitations", "limitations"),
            ("Recommended next steps", "recommended_next_steps"),
        ):
            if report.get(key):
                console.print(f"[bold]{heading}[/bold]")
                for item in report[key]:
                    console.print(f"  - {item}")
    if "__interrupt__" in result:
        console.print(
            f"\n[dim]Paused for review. Resume with: aml investigate --rank {rank} "
            f"--decision approve|reject|request_revision[/dim]"
        )


@app.command("report")
def report(
    case_id: Annotated[str, typer.Argument(help="Case to render.")],
    dataset: DatasetOpt = "HI-Small",
    write: Annotated[bool, typer.Option(help="Write to reports/ as Markdown.")] = False,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Render a stored case report as Markdown."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    from aml.reporting.render import render_markdown

    processed = out or paths.processed_dir()
    checkpoints = processed / "cases" / "checkpoints.sqlite"
    if not checkpoints.exists():
        raise typer.BadParameter(f"no cases at {checkpoints}; run `aml investigate` first")

    connection = sqlite3.connect(str(checkpoints))
    try:
        snapshot = SqliteSaver(connection).get_tuple(
            {"configurable": {"thread_id": case_id}}
        )
    finally:
        connection.close()
    if snapshot is None:
        raise typer.BadParameter(f"no case {case_id} in {checkpoints}")

    values = snapshot.checkpoint["channel_values"]
    draft = values.get("draft_report") or {}
    if not draft:
        raise typer.BadParameter(f"case {case_id} has no draft report yet")

    markdown = render_markdown(draft, values.get("verification"))
    if write:
        destination = paths.PROJECT_ROOT / "reports" / dataset / f"{case_id}.md"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown)
        console.print(f"written to {destination}")
    else:
        console.print(markdown)


@app.command("benchmark")
def benchmark(
    dataset: DatasetOpt = "HI-Small",
    seed: int = 0,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Compare measured detection F1 with the published AMLworld figures."""
    from aml.evaluation.detection import compare_to_published

    processed = out or paths.processed_dir()
    runs_dir = processed / "runs" / dataset
    if not runs_dir.exists():
        raise typer.BadParameter(f"no runs at {runs_dir}; run `aml train` first")

    measured = {}
    for path in sorted(runs_dir.glob(f"*-seed{seed}.json")):
        payload = json.loads(path.read_text())
        measured[payload["model_name"]] = payload["test"]["at_threshold"]["f1"]
    if not measured:
        raise typer.BadParameter(f"no seed-{seed} runs in {runs_dir}")

    comparison = compare_to_published(dataset, measured)
    table = Table("model", "source", "minority-class F1 (%)", "sd")
    for row in comparison.rows():
        table.add_row(
            row["model"],
            "published" if "published" in row["source"] else "measured",
            f"{row['f1_percent']:.2f}",
            f"{row['f1_sd']:.2f}" if row["f1_sd"] is not None else "—",
        )
    console.print(table)
    console.print(f"[yellow]{comparison.interpretation()}[/yellow]")
    console.print("[bold]Recorded protocol deviations[/bold]")
    for deviation in comparison.deviations:
        console.print(f"  - {deviation}")


@app.command("case-set")
def case_set(
    dataset: DatasetOpt = "HI-Small",
    model: Annotated[str, typer.Option(help="Model whose alerts to sample.")] = "xgboost",
    seed: int = 0,
    size: Annotated[int, typer.Option(help="Number of investigable cases.")] = 20,
    window_days: int = 7,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Sample a stratified evaluation case set and record its provenance."""
    from aml.detection.alerts import derive_account_labels
    from aml.evaluation.case_set import build_case_set

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    alerts = pl.read_parquet(
        processed / "alerts" / dataset / f"{model}-seed{seed}-test-alerts.parquet"
    )
    scores = pl.read_parquet(
        processed / "scores" / dataset / f"{model}-seed{seed}-test.parquet"
    )
    transactions = pl.scan_parquet(dataset_dir / "transactions.parquet").select(
        "transaction_id", "timestamp", "from_account_id", "to_account_id"
    )
    scored = scores.lazy().join(transactions, on="transaction_id", how="inner").collect()
    labels = derive_account_labels(
        scored, pl.read_parquet(paths.labels_path(dataset_dir)), window_days=window_days
    )

    result = build_case_set(alerts, labels, size=size, seed=seed)
    eval_dir = processed / "evaluation" / dataset
    eval_dir.mkdir(parents=True, exist_ok=True)
    result.cases.write_parquet(eval_dir / f"case-set-seed{seed}.parquet", compression="zstd")
    result.diagnostic.write_parquet(
        eval_dir / f"diagnostic-seed{seed}.parquet", compression="zstd"
    )
    (eval_dir / f"case-set-seed{seed}.json").write_text(
        json.dumps(result.summary(), indent=2, default=str) + "\n"
    )

    table = Table("stratum", "population", "sampled")
    for stratum, count in result.population.items():
        sampled = int(result.cases.filter(pl.col("stratum") == stratum).height)
        table.add_row(stratum, f"{count:,}", f"{sampled:,}" if sampled else "—")
    console.print(table)
    console.print(
        f"{result.cases.height} investigable cases · "
        f"{result.diagnostic.height:,} missed positives held as a diagnostic set · "
        f"population prevalence {result.population_prevalence:.4%}"
    )
    console.print(f"[dim]{result.strategy['note']}[/dim]")


@app.command("evaluate")
def evaluate(
    dataset: DatasetOpt = "HI-Small",
    model: Annotated[str, typer.Option(help="Detection model behind the alerts.")] = "xgboost",
    seed: int = 0,
    limit: Annotated[int, typer.Option(help="Cases to run (0 = all in the set).")] = 5,
    llm: Annotated[str, typer.Option(help="Local Ollama model.")] = "llama3.1:8b",
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Run the evaluation case set through the agent and report the metrics."""
    from aml.agent.llm import OllamaLLM
    from aml.agent.nodes import InvestigationNodes
    from aml.agent.state import new_state
    from aml.agent.toolset import ServiceToolset
    from aml.agent.workflow import compile_workflow
    from aml.evaluation.runner import run_evaluation
    from aml.evidence.ledger import EvidenceLedger
    from aml.mcp_server.service import CaseRegistration, InvestigationService

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    eval_dir = processed / "evaluation" / dataset
    case_path = eval_dir / f"case-set-seed{seed}.parquet"
    if not case_path.exists():
        raise typer.BadParameter(f"no case set at {case_path}; run `aml case-set` first")

    from aml.evaluation.case_set import take_balanced_subset

    cases = take_balanced_subset(pl.read_parquet(case_path), limit)
    summary = json.loads((eval_dir / f"case-set-seed{seed}.json").read_text())

    ledger = EvidenceLedger(eval_dir / f"evidence-seed{seed}.sqlite")
    service = InvestigationService(
        dataset_dir,
        ledger,
        dataset_version=dataset,
        model_path=processed / "models" / f"{dataset}-{model}-seed{seed}.joblib",
    )
    shared_llm = OllamaLLM(model=llm)

    def run_case(row: dict) -> dict:
        service.register_case(
            CaseRegistration(
                case_id=row["case_id"],
                account_id=row["account_id"],
                window_start=row["window_start"],
                window_end=row["window_end"],
                alert_score=float(row["alert_score"]),
                model_name=model,
                triggering_transaction_ids=tuple(row["transaction_ids"] or ()),
            )
        )
        nodes = InvestigationNodes(shared_llm, ServiceToolset(service), ledger)
        graph, close = compile_workflow(nodes, eval_dir / f"checkpoints-seed{seed}.sqlite")
        config = {"configurable": {"thread_id": row["case_id"]}}
        try:
            graph.invoke(
                new_state(
                    case_id=row["case_id"],
                    account_id=row["account_id"],
                    window_start=row["window_start"].isoformat(),
                    window_end=row["window_end"].isoformat(),
                    alert_score=float(row["alert_score"]),
                    model_name=model,
                    dataset_version=dataset,
                ),
                config,
            )
            return graph.get_state(config).values
        finally:
            close()

    console.print(f"running {cases.height} cases with {llm} ...")
    result = run_evaluation(cases, run_case, case_set_summary=summary, seed=seed)

    (eval_dir / f"evaluation-seed{seed}.json").write_text(
        json.dumps(result.to_dict(), indent=2, default=str) + "\n"
    )

    metrics = result.agent_metrics
    operational = result.operational()
    console.print(
        f"\n[bold]ESCR[/bold] micro {_pct(metrics.micro_escr)} · "
        f"macro {_pct(metrics.macro_escr)} · "
        f"95% CI {_ci(metrics.micro_escr_ci)}"
    )
    console.print(
        f"claims {metrics.total_claims} "
        f"(supported {metrics.supported_claim_count}, "
        f"partial {metrics.partially_supported_claim_count}, "
        f"unsupported {metrics.unsupported_claim_count}, "
        f"contradicted {metrics.contradicted_claim_count}) · "
        f"min per case {metrics.min_claims_per_case}"
    )
    console.print(
        f"completion {_pct(operational['completion_rate'], scale=100)} · "
        f"median {operational['median_seconds']:.0f}s · "
        f"p95 {operational['p95_seconds']:.0f}s · "
        f"tool success {_pct(operational['tool_call_success_rate'])}"
    )

    table = Table("target", "threshold", "measured", "outcome")
    for item in result.targets.results:
        table.add_row(
            item.description,
            f"{item.comparison} {item.threshold:g}{item.unit}",
            f"{item.measured:.2f}" if item.measured is not None else "—",
            {"pass": "[green]pass[/green]", "fail": "[red]fail[/red]"}.get(
                item.outcome, "[dim]not measured[/dim]"
            ),
        )
    console.print(table)
    console.print(f"[dim]{result.to_dict()['note']}[/dim]")


def _pct(value: float | None, scale: float = 1.0) -> str:
    return f"{value * scale:.1f}%" if value is not None else "undefined"


def _ci(interval: tuple[float | None, float | None]) -> str:
    low, high = interval
    return f"[{low:.1f}, {high:.1f}]" if low is not None else "not enough cases"


@app.command("demo")
def demo(
    raw: Annotated[Path | None, typer.Option(help="Where to write the demo CSVs.")] = None,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
    transactions: int = 6_000,
    accounts: int = 300,
    seed: int = 0,
) -> None:
    """Generate a miniature synthetic release and run the pipeline over it.

    For trying the system without the 475 MB download. Not usable for any
    measurement: the laundering pattern is crude and deliberately learnable.
    """
    from aml.demo import generate_demo_release

    raw_path = raw or paths.PROJECT_ROOT / "data" / "demo"
    out_path = out or paths.PROJECT_ROOT / "data" / "demo-processed"

    console.print(f"[bold]generating[/bold] {transactions:,} transactions -> {raw_path}")
    generate_demo_release(
        raw_path, dataset="HI-Small", transactions=transactions, accounts=accounts, seed=seed
    )

    console.print("[yellow]This is synthetic demo data. No measurement from it means "
                  "anything — it exists to prove the pipeline runs.[/yellow]")
    console.print("\nNow run, in order:")
    for command in (
        f"aml ingest   --dataset HI-Small --raw {raw_path} --out {out_path}",
        f"aml split    --dataset HI-Small --out {out_path}",
        f"aml features --dataset HI-Small --out {out_path}",
        f"aml validate --dataset HI-Small --out {out_path} --strict",
        f"aml train    --dataset HI-Small --out {out_path} --models lightgbm",
        f"aml alerts   --dataset HI-Small --out {out_path} --model lightgbm",
    ):
        console.print(f"  {command}")


def _case_records(checkpoints: Path) -> list[dict]:
    """Every case in a checkpoint store, as verification records."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    if not checkpoints.exists():
        return []
    connection = sqlite3.connect(str(checkpoints))
    try:
        thread_ids = [
            row[0]
            for row in connection.execute("SELECT DISTINCT thread_id FROM checkpoints")
        ]
        saver = SqliteSaver(connection)
        records = []
        for thread_id in thread_ids:
            snapshot = saver.get_tuple({"configurable": {"thread_id": thread_id}})
            if snapshot is None:
                continue
            values = snapshot.checkpoint["channel_values"]
            records.append(
                {
                    "case_id": values.get("case_id", thread_id),
                    "account_id": values.get("account_id"),
                    "verification": values.get("verification") or {},
                }
            )
    finally:
        connection.close()
    return records


@app.command("annotate")
def annotate(
    dataset: DatasetOpt = "HI-Small",
    seed: int = 0,
    sheet: Annotated[Path | None, typer.Option(help="Sheet path (CSV).")] = None,
    score: Annotated[
        bool, typer.Option("--score", help="Score a completed sheet instead of exporting.")
    ] = False,
    evaluation: Annotated[
        bool, typer.Option(help="Use the evaluation case store rather than cases/.")
    ] = True,
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Export claims for human annotation, or score a completed sheet.

    Without --score this writes a CSV with one row per claim, the evidence
    behind it, and two blank columns. It deliberately omits the model's own
    verdict: an annotator who can see it agrees with it more often, and the
    agreement figure would then measure anchoring rather than correctness.
    """
    from aml.evaluation.annotation import (
        build_annotation_sheet,
        load_annotations,
        score_judge_against_humans,
    )
    from aml.evidence.ledger import EvidenceLedger

    processed = out or paths.processed_dir()
    if evaluation:
        store = processed / "evaluation" / dataset
        checkpoints = store / f"checkpoints-seed{seed}.sqlite"
        ledger_path = store / f"evidence-seed{seed}.sqlite"
    else:
        store = processed / "cases"
        checkpoints = store / "checkpoints.sqlite"
        ledger_path = store / "evidence.sqlite"

    sheet_path = sheet or store / f"annotations-seed{seed}.csv"
    records = _case_records(checkpoints)
    if not records:
        raise typer.BadParameter(f"no cases found in {checkpoints}")

    if not score:
        frame = build_annotation_sheet(records, EvidenceLedger(ledger_path))
        if frame.height == 0:
            raise typer.BadParameter("those cases contain no claims to annotate")
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_csv(sheet_path)
        console.print(f"{frame.height} claims from {len(records)} cases -> {sheet_path}")
        console.print(
            "Fill [bold]human_status[/bold] with one of: supported, "
            "partially_supported, unsupported, contradicted. Leave a row blank to "
            "skip it."
        )
        console.print(
            "[dim]The model's verdict is deliberately not shown: seeing it would "
            "anchor your judgement and the agreement figure would measure that "
            "instead of correctness.[/dim]"
        )
        return

    if not sheet_path.exists():
        raise typer.BadParameter(f"no sheet at {sheet_path}; export one first")

    annotations = load_annotations(sheet_path)
    judged = [
        {"claim_key": f"{r['case_id']}::{i}", "status": claim.get("status")}
        for r in records
        for i, claim in enumerate((r["verification"] or {}).get("claims", []))
    ]
    report = score_judge_against_humans(annotations, judged)

    console.print(
        f"[bold]{report.compared}[/bold] claims compared · raw agreement "
        + (f"{report.raw_agreement:.1%}" if report.raw_agreement is not None else "—")
        + " · Cohen's kappa "
        + (f"{report.cohens_kappa:.3f}" if report.cohens_kappa is not None else "not reported")
    )
    if report.caveat:
        console.print(f"[yellow]{report.caveat}[/yellow]")

    if report.confusion:
        table = Table("human said", "judge said", "count")
        for (human, judge), count in sorted(
            report.confusion.items(), key=lambda kv: kv[1], reverse=True
        ):
            marker = "" if human == judge else " [red]x[/red]"
            table.add_row(human, judge + marker, str(count))
        console.print(table)
    console.print(
        f"judge too lenient on {report.optimistic_count} claim(s), "
        f"too harsh on {report.pessimistic_count}"
    )
    if report.unmatched_annotations:
        console.print(
            f"[yellow]{len(report.unmatched_annotations)} annotated claim(s) had no "
            "matching judged claim[/yellow]"
        )

    (store / f"agreement-seed{seed}.json").write_text(
        json.dumps(report.to_dict(), indent=2, default=str) + "\n"
    )


@app.command("profile")
def profile(
    dataset: DatasetOpt = "HI-Small",
    out: Annotated[Path | None, typer.Option(help="Processed Parquet directory.")] = None,
) -> None:
    """Summarise an ingested release: volumes, currencies, formats, prevalence."""
    from aml.profiling import LABEL_DERIVED_FIELDS, profile_dataset

    processed = out or paths.processed_dir()
    dataset_dir = processed / dataset
    result = asdict(profile_dataset(dataset_dir))

    # The profile in the dataset directory is agent-safe; prevalence is ground
    # truth and is written beside the labels instead.
    agent_safe = {k: v for k, v in result.items() if k not in LABEL_DERIVED_FIELDS}
    (dataset_dir / "profile.json").write_text(json.dumps(agent_safe, indent=2) + "\n")

    label_dir = processed / "labels" / dataset
    if label_dir.exists():
        label_stats = {k: result[k] for k in LABEL_DERIVED_FIELDS}
        (label_dir / "label_profile.json").write_text(json.dumps(label_stats, indent=2) + "\n")

    console.print_json(json.dumps(result))


if __name__ == "__main__":
    app()
