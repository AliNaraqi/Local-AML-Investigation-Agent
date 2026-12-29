"""Streamlit dashboard for the Local AML Investigation Agent.

Thin presentation over :mod:`aml.dashboard`. Every non-trivial decision — what
an alert queue contains, whether a review may be submitted, how a network is
laid out — lives in that package and is unit tested; this file arranges widgets.

Run with::

    streamlit run dashboard/app.py --server.address 127.0.0.1

Bound to localhost by default. Nothing here reaches the network: the panels read
local Parquet, local SQLite and a local model.
"""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from aml import paths
from aml.dashboard.network import layout_network
from aml.dashboard.queries import (
    load_agent_observability,
    load_alert_queue,
    load_case_index,
    load_model_performance,
)
from aml.dashboard.review import DECISIONS, ReviewError, ReviewSubmission, submit_review
from aml.reporting.render import render_markdown

st.set_page_config(page_title="AML Investigation Agent", layout="wide")

CAVEAT = (
    "An alert is a model prioritisation signal, not evidence of criminal intent "
    "or proof of money laundering. Data is synthetic (IBM AMLworld); this is a "
    "research system, not a production compliance system."
)


# --- shared state -----------------------------------------------------------


@st.cache_data(show_spinner=False)
def _alerts(processed: str, dataset: str, model: str, seed: int, _cases_key: int):
    cases = load_case_index(Path(processed) / "cases" / "checkpoints.sqlite")
    return load_alert_queue(Path(processed), dataset, model, seed, cases=cases).to_dicts()


@st.cache_data(show_spinner=False)
def _cases(processed: str):
    return load_case_index(Path(processed) / "cases" / "checkpoints.sqlite").to_dicts()


@st.cache_data(show_spinner=False)
def _performance(processed: str, dataset: str, seed: int):
    return load_model_performance(Path(processed), dataset, seed).to_dicts()


def _case_state(processed: Path, case_id: str) -> dict:
    """Full checkpointed state for one case."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    path = processed / "cases" / "checkpoints.sqlite"
    if not path.exists():
        return {}
    connection = sqlite3.connect(str(path))
    try:
        snapshot = SqliteSaver(connection).get_tuple(
            {"configurable": {"thread_id": case_id}}
        )
    finally:
        connection.close()
    return snapshot.checkpoint["channel_values"] if snapshot else {}


# --- sidebar ----------------------------------------------------------------

st.sidebar.title("AML Investigation Agent")
processed_dir = Path(
    st.sidebar.text_input("Processed data directory", str(paths.processed_dir()))
)
dataset = st.sidebar.selectbox("Dataset", ["HI-Small", "LI-Small", "HI-Medium"], index=0)
model = st.sidebar.selectbox("Detection model", ["xgboost", "lightgbm", "logistic_regression"])
seed = st.sidebar.number_input("Seed", value=0, step=1)
reviewer = st.sidebar.text_input("Reviewer name", help="Required to submit any decision.")
st.sidebar.caption(CAVEAT)

if not processed_dir.exists():
    st.warning(
        f"No processed data at `{processed_dir}`. Run `aml ingest`, `aml features`, "
        "`aml train` and `aml alerts` first — the panels below describe what each "
        "step produces."
    )

alerts = _alerts(str(processed_dir), dataset, model, int(seed), 0)
cases = _cases(str(processed_dir))

queue_tab, network_tab, evidence_tab, review_tab, performance_tab, observability_tab = st.tabs(
    [
        "Alert queue",
        "Transaction network",
        "Evidence explorer",
        "Case review",
        "Model performance",
        "Agent observability",
    ]
)


# --- 1. alert queue ---------------------------------------------------------

with queue_tab:
    st.header("Alert queue")
    if not alerts:
        st.info("No alerts yet. Run `aml alerts` to generate them.")
    else:
        frame = pl.DataFrame(alerts)
        statuses = sorted(set(frame["review_status"]))
        chosen = st.multiselect("Status", statuses, default=statuses)
        shown = frame.filter(pl.col("review_status").is_in(chosen))
        st.metric("Alerts", f"{frame.height:,}", f"{shown.height:,} shown")
        st.dataframe(
            shown.select(
                "account_id",
                "alert_score",
                "scored_transaction_count",
                "window_start",
                "window_end",
                "review_status",
                "case_id",
            ).to_pandas(),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "`scored_transaction_count` counts transactions the model scored, which "
            "is a subset of those in the window — scores exist only for the "
            "evaluated split. The evidence layer reports the full figure."
        )


# --- 2. transaction network -------------------------------------------------

with network_tab:
    st.header("Transaction network")
    st.caption(
        "A bounded subgraph from the read-only MCP tool: limited by hops, node "
        "count and the investigation window."
    )
    if not alerts:
        st.info("No alerts to draw a network for.")
    else:
        account_ids = [a["account_id"] for a in alerts]
        account = st.selectbox("Account", account_ids)
        hops = st.slider("Hops", 1, 3, 1)
        max_nodes = st.slider("Maximum nodes", 10, 200, 40, step=10)

        if st.button("Load network"):

            from aml.mcp_server.queries import CaseScope, EvidenceQueries, QueryLimits

            row = next(a for a in alerts if a["account_id"] == account)
            queries = EvidenceQueries(processed_dir / dataset)
            scope = CaseScope(
                case_id="DASHBOARD",
                account_id=account,
                window_start=row["window_start"],
                window_end=row["window_end"],
            )
            result = queries.get_account_network(
                scope, hops=hops, limits=QueryLimits(max_nodes=max_nodes)
            )
            layout = layout_network(result, account)

            if layout.is_empty:
                st.info("No counterparties in this window.")
            else:
                figure = go.Figure()
                for edge in layout.edges:
                    figure.add_trace(
                        go.Scatter(
                            x=[edge["x0"], edge["x1"]],
                            y=[edge["y0"], edge["y1"]],
                            mode="lines",
                            line={"width": 1, "color": "#999"},
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
                figure.add_trace(
                    go.Scatter(
                        x=[n["x"] for n in layout.nodes],
                        y=[n["y"] for n in layout.nodes],
                        mode="markers",
                        marker={
                            "size": [22 if n["is_subject"] else 12 for n in layout.nodes],
                            "color": [
                                "#d62728" if n["is_subject"] else "#1f77b4"
                                for n in layout.nodes
                            ],
                        },
                        text=[n["account_id"] for n in layout.nodes],
                        hovertemplate="%{text}<extra></extra>",
                        showlegend=False,
                    )
                )
                figure.update_layout(
                    xaxis={"visible": False},
                    yaxis={"visible": False},
                    height=520,
                    margin={"l": 0, "r": 0, "t": 0, "b": 0},
                )
                st.plotly_chart(figure, use_container_width=True)
                if layout.truncated:
                    st.warning(layout.caption())
                else:
                    st.caption(layout.caption())


# --- 3. evidence explorer ---------------------------------------------------

with evidence_tab:
    st.header("Evidence explorer")
    st.caption(
        "Every tool result recorded for a case, with the parameters that produced "
        "it, its dataset version and its content hash."
    )
    if not cases:
        st.info("No cases yet. Run `aml investigate` to open one.")
    else:
        from aml.evidence.ledger import EvidenceLedger

        case_id = st.selectbox("Case", [c["case_id"] for c in cases], key="evidence_case")
        ledger_path = processed_dir / "cases" / "evidence.sqlite"
        if not ledger_path.exists():
            st.info("No evidence ledger yet.")
        else:
            records = EvidenceLedger(ledger_path).list_for_case(case_id)
            if not records:
                st.info(f"No evidence recorded for {case_id}.")
            for record in records:
                label = f"{record.evidence_id} — {record.tool}"
                if record.is_error:
                    label += "  (failed)"
                with st.expander(label):
                    if record.is_error:
                        st.error(record.error)
                    st.caption(
                        f"dataset `{record.dataset_version}` · as of `{record.as_of}` · "
                        f"retrieved `{record.retrieved_at}` · "
                        f"sha256 `{record.evidence_hash[:16]}…`"
                    )
                    st.write("**Parameters**")
                    st.json(record.parameters, expanded=False)
                    st.write("**Result**")
                    st.json(record.result, expanded=False)


# --- 4. case review ---------------------------------------------------------

with review_tab:
    st.header("Case review")
    if not cases:
        st.info("No cases to review.")
    else:
        case_id = st.selectbox("Case", [c["case_id"] for c in cases], key="review_case")
        state = _case_state(processed_dir, case_id)
        status = state.get("review_status", "unknown")
        report = state.get("draft_report") or {}
        verification = state.get("verification") or {}

        columns = st.columns(4)
        columns[0].metric("Status", status)
        columns[1].metric("Report version", state.get("report_version", 0))
        escr = verification.get("escr")
        columns[2].metric("ESCR", f"{escr:.1f}%" if escr is not None else "undefined")
        columns[3].metric("Claims", verification.get("verifiable_count", 0))

        if verification.get("claims"):
            st.subheader("Claim verification")
            st.dataframe(
                pl.DataFrame(
                    [
                        {
                            "status": claim["status"],
                            "gate": claim.get("gate"),
                            "claim": claim["claim"],
                            "reason": claim["reason"],
                        }
                        for claim in verification["claims"]
                    ]
                ).to_pandas(),
                use_container_width=True,
                hide_index=True,
            )

        if report:
            st.subheader("Report")
            st.markdown(render_markdown(report, verification))

        st.subheader("Decision")
        if status != "awaiting_review":
            st.info(
                f"This case is `{status}`. Only a case paused for review can be decided."
            )
        else:
            decision = st.radio("Decision", DECISIONS, horizontal=True)
            note = st.text_area(
                "Note",
                help="Required for a revision request, so the next draft is not a guess.",
            )
            if st.button("Submit decision", type="primary"):
                try:
                    from aml.agent.llm import OllamaLLM
                    from aml.dashboard.review import build_review_graph
                    from aml.evidence.ledger import EvidenceLedger

                    graph, close = build_review_graph(
                        dataset_dir=processed_dir / dataset,
                        ledger=EvidenceLedger(processed_dir / "cases" / "evidence.sqlite"),
                        llm=OllamaLLM(),
                        checkpoint_path=processed_dir / "cases" / "checkpoints.sqlite",
                        model_path=processed_dir
                        / "models"
                        / f"{dataset}-{model}-seed{seed}.joblib",
                    )
                    try:
                        submit_review(
                            ReviewSubmission(case_id, decision, reviewer, note or None),
                            graph,
                            current_status=status,
                        )
                    finally:
                        close()
                except ReviewError as error:
                    st.error(str(error))
                else:
                    st.cache_data.clear()
                    st.success(f"{case_id}: {decision} recorded by {reviewer}.")
                    st.rerun()


# --- 5. model performance ---------------------------------------------------

with performance_tab:
    st.header("Model performance")
    performance = _performance(str(processed_dir), dataset, int(seed))
    if not performance:
        st.info(f"No published figures or local runs for {dataset}.")
    else:
        frame = pl.DataFrame(performance)
        figure = go.Figure()
        for source in sorted(set(frame["source"])):
            subset = frame.filter(pl.col("source") == source)
            figure.add_trace(
                go.Bar(
                    x=subset["model"].to_list(),
                    y=subset["f1_percent"].to_list(),
                    name=source,
                    error_y={
                        "type": "data",
                        "array": [v if v is not None else 0 for v in subset["f1_sd"]],
                        "visible": True,
                    },
                )
            )
        figure.update_layout(
            yaxis_title="minority-class F1 (%)", height=430, barmode="group"
        )
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(frame.to_pandas(), use_container_width=True, hide_index=True)
        st.warning(
            "Measured and published figures are **not directly comparable**: the "
            "features (point-in-time account history, no graph features), split "
            "boundaries, hyperparameters and seed count all differ from the paper, "
            "and scoring here is strictly point-in-time. Read the measured values "
            "as a different feature set under a related protocol."
        )


# --- 6. agent observability -------------------------------------------------

with observability_tab:
    st.header("Agent observability")
    records = []
    for case in cases:
        state = _case_state(processed_dir, case["case_id"])
        records.append(
            {
                "case_id": case["case_id"],
                "review_status": state.get("review_status"),
                "tool_calls": state.get("tool_calls", []),
                "verification": state.get("verification") or {},
                "seconds": None,
            }
        )
    observability = load_agent_observability(records)

    if not observability["case_count"]:
        st.info("No cases yet.")
    else:
        columns = st.columns(4)
        columns[0].metric("Cases", observability["case_count"])
        rate = observability["tool_success_rate"]
        columns[1].metric("Tool success", f"{rate:.1f}%" if rate is not None else "—")
        micro = observability["micro_escr"]
        columns[2].metric("ESCR (micro)", f"{micro:.1f}%" if micro is not None else "undefined")
        columns[3].metric(
            "Citation problems", observability["cases_with_citation_problems"]
        )

        st.subheader("Review outcomes")
        st.bar_chart(observability["review_outcomes"])

        if observability["failing_tools"]:
            st.subheader("Failing tools")
            st.json(observability["failing_tools"])

        evaluation = processed_dir / "evaluation" / dataset / f"evaluation-seed{int(seed)}.json"
        if evaluation.exists():
            st.subheader("Last evaluation run")
            payload = json.loads(evaluation.read_text())
            st.json(payload["operational"], expanded=False)
            st.dataframe(
                pl.DataFrame(payload["targets"]["results"]).to_pandas(),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(payload["note"])
