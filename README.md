# Local AML Investigation Agent

End-to-end, fully local Anti-Money Laundering platform: predictive detection, graph
analytics, an evidence-grounded LangGraph investigation agent, claim verification and
human approval. 

This is a research and portfolio system, not a production compliance system. An alert is not evidence of criminal intent or proof of money laundering.


## Architecture

```mermaid
flowchart TB
    subgraph raw["Raw release (read-only)"]
        CSV["IBM AMLworld CSV<br/>5.08M transactions"]
    end

    subgraph ingest["Phase 1 — ingestion"]
        ING["Positional parse<br/>canonical ids<br/>chronological sort"]
    end

    subgraph agentvisible["Agent-visible artifacts"]
        TX["transactions.parquet"]
        ACC["accounts.parquet"]
        FEAT["features.parquet<br/>37 point-in-time features"]
    end

    subgraph groundtruth["Ground truth — sibling dirs, never agent-reachable"]
        LAB["labels/<br/>is_laundering"]
        PAT["evaluation/<br/>laundering typologies"]
    end

    subgraph detect["Phase 2 — detection"]
        MODEL["LightGBM / XGBoost / LogReg<br/>fit on train"]
        THRESH["Threshold chosen<br/>on validation only"]
        ALERT["Account-window alerts<br/>aggregated + deduped"]
    end

    subgraph mcp["Phase 3 — read-only MCP server (stdio)"]
        TOOLS["9 tools, closed set<br/>no SQL surface<br/>case-scoped"]
        LEDGER[("Evidence ledger<br/>insert-only, hashed")]
    end

    subgraph agent["Phase 4 — LangGraph agent"]
        PLAN["plan → gather → analyze → draft"]
        VERIFY["Phase 5 — verify<br/>1. citations<br/>2. arithmetic<br/>3. judge"]
        REVISE["revise<br/>downgrade / remove"]
    end

    HUMAN{{"Human review<br/>interrupt + SQLite checkpoint"}}
    OUT["Approved / rejected case<br/>+ audit trail"]

    subgraph obs["Phases 6-7"]
        EVAL["ESCR, targets, ablations"]
        DASH["Streamlit dashboard"]
    end

    CSV --> ING
    ING --> TX & ACC & LAB & PAT
    TX --> FEAT
    FEAT --> MODEL
    LAB -. "join happens only here" .-> MODEL
    MODEL --> THRESH --> ALERT
    ALERT --> PLAN
    TX & ACC & FEAT --> TOOLS
    TOOLS <--> PLAN
    TOOLS --> LEDGER
    LEDGER --> VERIFY
    PLAN --> VERIFY
    VERIFY -- "unresolved, budget left" --> PLAN
    VERIFY -- "unresolved, no budget" --> REVISE
    REVISE --> HUMAN
    VERIFY -- "clean" --> HUMAN
    HUMAN -- "approve / reject" --> OUT
    HUMAN -- "request revision" --> PLAN
    OUT --> DASH
    LEDGER --> EVAL
    LAB -. "evaluation only" .-> EVAL

    classDef secret fill:#ffe6e6,stroke:#c00,stroke-width:2px
    classDef gate fill:#fff4d6,stroke:#d68910,stroke-width:2px
    class LAB,PAT secret
    class HUMAN gate
```

### The two boundaries that matter

**Ground truth never reaches the agent.** Labels and typology annotations live in *sibling*
directories of the dataset, so anything that walks or globs the dataset directory cannot reach
them. The MCP server registers only the agent-visible Parquet as views — there is no query,
well-formed or malicious, that returns a label. Four validation checks fail the build if one
appears, including an exact-schema allowlist on the transaction table that catches a
ground-truth column under *any* name.

**The agent drafts; a human decides.** The approval gate is a LangGraph `interrupt` over a
SQLite checkpointer, so the decision arrives from outside the graph and cannot be produced by
the model. A resume value the graph does not recognise re-asks rather than guessing. The agent
cannot approve a case, file a report, restrict an account, or assert criminal intent.

### Where each decision is made

| Decision | Made by |
|---|---|
| Which optional tools to call | model proposes → graph filters against a closed set |
| Which tools always run | graph — four are mandatory |
| Tool arguments | graph — fixed per tool, so no request for 100,000 rows |
| Monetary totals and counts | SQL aggregates, never the model |
| Whether a statement is a fact | model proposes → a citation to nonexistent evidence is downgraded |
| Whether a figure is real | deterministic, before any model sees it |
| Whether a claim is supported | an independent judge call, never the writer's self-assessment |
| Whether the case is approved | **a human only** |

## Example output

[`examples/`](examples/) holds real artifacts from runs against the actual HI-Small release —
not fixtures — so the system can be inspected without downloading 475 MB or waiting on
CPU inference:

| file | what it shows |
|---|---|
| `01-dataset-profile.json` | measured dataset statistics, with no label-derived figure in it |
| `02-chronological-splits.json` | timestamp boundaries and realised fractions |
| `03-detection-run-xgboost.json` | a full training run: params, seed, metrics, top features |
| `04-account-alert-evaluation.json` | account-level operating point, selected on validation |
| `05-evaluation-case-set.json` | stratified case set with missed positives held separately |
| `06-evidence-ledger.json` | every tool result from one investigation, hashed and parameterised |
| `07-claim-verification.json` | the three gates on a real case (ESCR 33.3%) |
| `08-investigation-report.txt` | a rendered report, findings keeping kind and citations |
| `09-cli-session.txt` | terminal output of the pipeline commands |

`07` is worth reading closely: it contains a claim the numeric gate graded *contradicted* that
was actually **true** — the gate did not count collection lengths as evidence figures, so it
rejected a correct statement about the number of currencies. That run is what found the defect.

## Deliverables

All twelve from plan §10:

- [x] Reproducible AMLworld data and feature pipeline
- [x] Detection model with temporal benchmark comparison
- [x] Account risk alert generator
- [x] Read-only local MCP server
- [x] Persistent Ollama-powered LangGraph investigation agent
- [x] Evidence ledger and report generation
- [x] Deterministic and qualitative claim verification
- [x] Human approval workflow
- [x] Local MLflow experiments and agent traces
- [x] Interactive investigation dashboard
- [x] Automated tests, pinned dependencies and offline deployment
- [x] Research-style evaluation report with protocol deviations and limitations



## Phase 1 — the data pipeline

```bash
.venv/bin/aml datasets                      # which releases are present locally
.venv/bin/aml ingest   --dataset HI-Small   # CSV -> label-isolated Parquet
.venv/bin/aml split    --dataset HI-Small   # chronological 60/20/20 boundaries
.venv/bin/aml validate --dataset HI-Small --strict
.venv/bin/aml features --dataset HI-Small   # strictly point-in-time features
.venv/bin/aml profile  --dataset HI-Small
```

Override locations with `AML_RAW_DIR` and `AML_PROCESSED_DIR`, or `--raw` / `--out`.

### Output layout

```text
data/processed/
├── HI-Small/
│   ├── transactions.parquet            # agent-visible; no label column exists here
│   ├── accounts.parquet
│   ├── features.parquet                # 37 strictly causal features
│   ├── splits.parquet  splits.json
│   ├── profile.json
│   ├── transactions_manifest.json      # source checksum, counts, time span
│   └── accounts_manifest.json
├── labels/
│   └── HI-Small/
│       ├── transaction_labels.parquet  # is_laundering — training/evaluation only
│       └── label_profile.json          # prevalence is ground truth too
└── evaluation/
    └── HI-Small/
        └── laundering_patterns.parquet # typology ground truth — never agent-visible
```

**Label isolation is structural.** Ground truth lives in *sibling* directories of the dataset
directory, never inside it, so anything that walks or globs `HI-Small/` — a future MCP tool, a
notebook, a loader — cannot reach a label by accident. Prevalence counts are ground truth too,
so they go to `label_profile.json` and are excluded from the dataset manifest.

`aml validate --strict` exits non-zero on four separate guards:

| Check | What it catches |
|---|---|
| `transaction_schema` | an **exact** allowlist — any extra column fails whatever it is named |
| `no_label_columns_in_transactions` | a ground-truth column by name (12 markers) |
| `no_label_columns_in_features` | the same, on the table models actually read |
| `no_ground_truth_files_in_dataset_dir` | a stray label or pattern *file* beside the tables |

The schema check is the load-bearing one: a denylist can always be defeated by a name nobody
anticipated, so the transaction table is pinned to an exact column set instead.

### Measured HI-Small facts

| | |
|---|---:|
| Transactions | 5,078,345 |
| Labeled laundering | 5,177 (0.1019%) |
| Accounts (registry / transacting) | 518,581 / 515,088 |
| Banks / entities | 30,470 / 166,207 |
| Observation window | 2022-09-01 .. 2022-09-18 (17.7 days) |
| Laundering attempts / annotated lines | 370 / 3,209 |
| Ingest wall time | ~12 s |
| Feature build wall time | ~4 min 16 s |

Three facts that shape later phases:

- **Prevalence is not stationary.** Chronological splits give 0.0754% / 0.1064% / 0.1769%
  positive rate for train / validation / test. A threshold tuned on validation sits at a
  different operating point on test.
- **Only 62% of positives carry a typology annotation** (3,209 of 5,177), so
  typology-stratified evaluation cannot cover the remaining 1,968.
- **Amounts are heavy-tailed** (USD median 904, p99 3.1M, max 1.66e10) and span 15
  currencies with no conversion table, so amounts are never pooled across currencies.

### Point-in-time features

37 features per transaction: transaction-intrinsic (log amounts, FX ratio, hour, weekday
as Polars' 1–7 with Monday=1, self-transfer, cross-currency) plus account history for **both**
sides under `from_` and `to_` prefixes — prior event / sent / received counts, distinct
counterparties, distinct payment formats, repeat-counterparty count, seconds since the previous
event, and same-currency amount sum / mean / max / log z-score / log ratio to prior mean.

**"As of" means strictly earlier timestamp, not earlier row.** Timestamps are
minute-resolution and roughly two hundred HI-Small transactions share any given minute, so
their order within that minute is CSV file order rather than chronology. Every feature is
read at the first row of the current minute: rows sharing a minute all see identical
history, and the whole minute becomes visible to the next one.

That guarantee is audited against the real release, not just the fixtures — across the
237,820 (sending account, minute) groups holding more than one transaction, the largest with
103, no feature varies inside a group:

```bash
.venv/bin/python -m pytest -m slow     # real-data leakage audits
```

Cold start is real and not a defect: 8.59% of transactions are the sending account's first
observed event, over a 17.7-day window.

**Amount deviation uses plain `log`, not `log1p`.** The deviation statistics measure *relative*
change, and only `log` is scale-free — a five-fold jump is the same distance at 0.01→0.05 as at
1000→5000. Under `log1p`, `log1p(x) ≈ x` below 1, so Bitcoin amounts near 0.01 collapse to
near-zero spread and any variance floor on them becomes an absolute threshold on raw amounts.
(`log1p` is still right for the model's own amount feature, where zero must map to zero.)

A z-score also needs a usable scale estimate, so it is gated at two or more priors with a
log standard deviation above 0.05 — a measured floor, an order of magnitude below the 0.369
5th percentile of real variation. Accounts that repeat a near-identical amount get no z-score
at all; one real account paid 2119.53, then 2116.39, then 378,470,000, where a "sigma count"
measures rounding rather than behaviour. Their magnitude is carried by
`amount_log_ratio_to_prior_mean`, which needs no variance estimate and reads directly as
"e^ratio times this account's usual amount". Resulting distribution: 85.6% of rows scored,
median |z| 0.63, p99.9 24.5, max 253.

## Phase 2 — detection

```bash
uv pip install -e ".[dev,detection]"
.venv/bin/aml train  --dataset HI-Small --models all
.venv/bin/aml alerts --dataset HI-Small --model xgboost
.venv/bin/aml explain HI-Small-04737309 --model xgboost
```

### Protocol

Fit on **train**, choose the operating threshold on **validation**, evaluate **test** once at
that frozen threshold. Test is read exactly once per run, after the threshold is fixed.
Runs are logged to a local MLflow SQLite store (`mlruns/`) — no tracking server, no network.

### Transaction-level results (HI-Small test split)

| model | F1 | precision | recall | AP | ROC-AUC | flagged | fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| lightgbm | **0.6619** | 0.9269 | 0.5147 | 0.6691 | 0.9838 | 998 | 50 s |
| xgboost | 0.6601 | 0.6469 | 0.6739 | **0.7042** | **0.9873** | 1,872 | 106 s |
| logistic_regression | 0.4253 | 0.4329 | 0.4179 | 0.3794 | 0.9631 | 1,735 | 43 s |

For reference, the NeurIPS 2023 paper reports 0.6323 ± 0.0017 minority-class F1 for
GFP + XGBoost on HI-Small. **These numbers are not a like-for-like win over it.** The protocol
here matches the paper's chronological 60/20/20 split, but the features do not: this uses
point-in-time account history rather than the paper's Graph Feature Preprocessor, and the exact
split boundaries, hyperparameters and tie handling are this project's own. Read it as "a
competitive non-graph baseline", not as a benchmark result.

The two tree models sit at genuinely different operating points despite near-identical F1:
LightGBM flags 998 transactions at 93% precision, XGBoost flags 1,872 at 65% precision for 16
more points of recall. Which one is right is an operational choice, not a modelling one.

### Account-level alerts (HI-Small test split)

| split | precision | recall | F1 | alerts | alerts/day | account-windows |
|---|---:|---:|---:|---:|---:|---:|
| validation | 0.2523 | 0.6482 | 0.3632 | 3,936 | 1,867.5 | 236,104 |
| test | 0.2783 | 0.7019 | 0.3986 | 5,609 | 560.7 | 356,463 |

`max_score` aggregation at threshold 0.038579 over 7-day windows — both chosen on validation.

**These are not comparable with the transaction figures above, or with the paper.** A different
population (account-windows, not transactions) answering a different question. Note also that
alerts/day is *not* comparable across splits: test spans 10 days against validation's 2.1, so
it shows more alerts at a lower daily rate.

### Explanations

Exact SHAP (`TreeExplainer`) per transaction, computed on demand rather than in bulk — an
investigation needs the few transactions behind one alert, not 5M attributions. Linear models
are **refused** rather than silently explained with an approximate explainer, since this output
is cited as evidence in Phase 5. Missing feature values render as "not available", never `nan`.

## Phase 3 — the read-only MCP evidence server

```bash
uv pip install -e ".[dev,detection,agent]"
.venv/bin/aml serve --case-id CASE-001 --account-id 1244:800A79350 \
  --window-start 2022-09-08T00:00:00 --window-end 2022-09-15T00:00:00
```

Nine tools over stdio: `get_account_profile`, `get_transactions`,
`get_transaction_summary`, `get_counterparties`, `get_account_network`,
`analyze_behavior`, `get_model_explanation`, `get_evidence`, `retrieve_policy`.

### What makes it safe to point an LLM at

| Property | How it holds |
|---|---|
| Cannot read ground truth | only agent-visible Parquet is registered as a view; labels and typologies live in sibling directories no code path names |
| No SQL surface | every query is a fixed statement with bound parameters; the class exposes no `execute` or `query` method |
| Cannot widen its own scope | the account and window come from the case registration, never from a tool argument — no tool accepts `account_id`, `window_start`, `window_end` or `sql` |
| Cannot write anything | no tool name contains a mutating verb, and the DuckDB views are read-only |
| Cannot read another case | the ledger enforces case scoping on retrieval, so an id from another investigation raises |
| Cannot escape via a transaction id | ids are predictable (`HI-Small-03766997`), so every per-transaction call checks the transaction against the case scope first |
| Tool output is data, not instructions | every result carries that notice, and nothing in a result can direct the investigation |

### Evidence ledger

Every retrieval is recorded in SQLite before it can be cited, keyed
`CASE-001-E-001`, and carries its parameters, its result, the dataset version, a
retrieval timestamp and a SHA-256 over its content. Records are insert-only and frozen.

**Failures are recorded as failures.** A tool that errors writes an error record with an empty
result and re-raises — the agent cannot quietly substitute what it expected the tool to return.
Re-reading evidence deliberately creates no new record, so verification cannot inflate its own
denominator.

### Deterministic figures

Monetary totals and counts are SQL aggregates, returned with the transaction ids behind them so
any cited figure can be re-derived. They are computed **per currency**: the release mixes 15
with no conversion table, so `get_transaction_summary` has no `total_amount` field at all.

`get_account_profile` returns `unavailable_fields` — KYC status, beneficial ownership, account
opening date, risk rating, source of funds — so the agent states the gap rather than inferring
it. `analyze_behavior` returns `comparable: false` with a reason when an account has no history
before the window, which over a 17.7-day dataset is common.

### Counting caveat

An alert's `scored_transaction_count` counts transactions the model *scored*, which is a subset
of those in the window — scores exist only for the split being evaluated. On a real HI-Small
alert that was 19 against the evidence layer's 23 for the same window. The field is named for
what it counts so a report cannot present the two as one number.

## Phase 4 — the investigation agent

```bash
.venv/bin/aml investigate --dataset HI-Small --rank 0
# ... reviewer reads the draft, then:
.venv/bin/aml investigate --rank 0 --decision approve --note "Totals verified."
```

Explicit nodes and bounded branching, not an autonomous loop:

```text
intake → plan → gather → analyze → draft → verify ──┐
            ↑                                        │ unresolved claims and
            └────────────────────────────────────────┘ gather rounds remain
                                   │
                 revise ←──────────┘ unresolved, no rounds left
                    └──→ finalize ──→ review (interrupt)
                                        ├─ approve          → approved
                                        ├─ reject           → rejected
                                        ├─ request_revision → plan
                                        └─ anything else    → ask again
```

### The agent proposes; the graph decides

| Decision | Who makes it |
|---|---|
| Which optional tools to call | model proposes, graph filters against a closed set |
| Which tools are called regardless | graph — four are mandatory, so a report can't omit the account's own activity |
| Tool arguments | graph — fixed per tool, so a model cannot request 100,000 rows |
| Whether a statement is a fact | model proposes; a citation to nonexistent evidence is downgraded to an inference |
| Whether a claim is supported | an independent judge call, never the writer's self-assessment |
| Whether the case is approved | **a human only** — it arrives through `interrupt`, from outside the graph |

**Verification failure is never a pass.** A judge that raises, returns an unrecognised status,
or is handed a claim citing nonexistent evidence all resolve to `unsupported`. Unsupported
claims are relabelled as unresolved hypotheses; contradicted ones are removed and recorded in
`limitations`.

**The pause outlives the process.** State is checkpointed to SQLite after every node, so a case
can wait days for a reviewer and resume on the same `thread_id` — verified by approving a real
case from a separate process.

### Verified on a real alert

`llama3.1:8b`, top-scoring HI-Small alert, 11m15s (inference is CPU-bound on this machine —
Ollama reports `size_vram: 0`, so each structured call takes minutes).

Four evidence records retrieved, three factual claims made, all three judged supported — and
all three independently checked by hand against the evidence:

| claim | cited | evidence actually says |
|---|---|---|
| associated with Corporation #1301 | `E-001` | `entity_name: 'Corporation #1301'` |
| 23 transactions in the window | `E-002` | `transaction_count: 23` (16 sent / 7 received) |
| at least 5 counterparties | `E-004` | `counterparty_count: 5` |

The report also carried two alternative explanations, the full missing-fields limitation, and
next steps phrased as proposals for a reviewer rather than actions taken. Zero errors.

Graph tests run against a scripted model satisfying the same contract, so they exercise real
node logic deterministically rather than asserting against a multi-minute model call.

## Phase 5 — reporting and claim verification

```bash
.venv/bin/aml report CASE-0000 --dataset HI-Small          # render as Markdown
.venv/bin/aml report CASE-0000 --write                     # write to reports/
```

### Three gates, in order, each able only to fail a claim

| # | Gate | Catches | Decided by |
|---|---|---|---|
| 1 | Citation integrity | a citation that is missing, belongs to another case, points at an **error record**, or falls outside the window | code |
| 2 | Arithmetic | a figure that appears nowhere in the evidence the claim cites | code |
| 3 | Qualitative support | a sentence the evidence does not actually show | an independent judge call |

The order is the point: **a fabricated figure never reaches the model.** A test asserts the
judge is not called at all when a figure is absent from the cited evidence — otherwise an 8B
model gets the chance to rationalise invented arithmetic. Plan §5 requires deterministic tests
for numerical claims and forbids the writer's self-assessment being the sole evaluator; before
this phase, every claim including arithmetic went to the judge.

**Gate 2 is a necessary condition, not a sufficient one.** Finding `23` somewhere in the
evidence does not make "there were 23 transactions" true — the sentence could attach the figure
to the wrong quantity — so it only fails claims. What it reliably catches is the fabricated
figure, which is the failure a reader cannot detect unaided. Details that matter: dates,
timestamps and evidence ids are stripped before extraction (`2022-09-01` is not three figures);
booleans are excluded from evidence numbers (`True == 1` would satisfy "one transaction");
figures inside strings *are* read (`Corporation #1301`); tolerance is one cent, so reformatting
matches but rounding a total does not.

An unmatched figure grades **contradicted**, not unsupported — the evidence that was supposed to
contain it does not.

### ESCR

```text
ESCR = 100 × fully_supported_claims / all_verifiable_claims
```

**Undefined, not 100%, for a report that asserts nothing** — scoring an empty report as perfect
would reward saying nothing. Reference validity is likewise `None` rather than 1.0 when nothing
was cited.

Claims are split on structural boundaries only (sentence ends, semicolons, conjunctions joining
two full clauses) and never by a model. This under-splits rather than over-splits, which is
safer — a bad split detaches a figure from the quantity it describes. Figure-level granularity
comes back via gate 2, which checks each number separately. Because under-splitting flatters
ESCR, finding completeness has to be reported next to it in Phase 6, as the plan says.

### What the rendered report keeps

Findings render as a table with `kind` and evidence ids intact, so `Fact` and
`Hypothesis — not established` stay visibly different and each statement shows what it rests on.
Empty honesty sections print "No alternative explanations were identified" rather than
disappearing — an absent section reads as "not applicable", a different claim from "none found".
Approval status sits above the first finding, because a draft mistaken for an approved finding
is the worst way to misread it.

**Known limitation of this model.** On the real run `llama3.1:8b` filled every schema-required
field but left the optional prose sections (`account_information`, `activity_analysis`,
`counterparty_assessment`, `model_explanation`) blank, so they render as "_Not provided._".
Left as is: forcing them would invite padding, and an honest blank beats invented prose. A
stronger model should be expected to fill them.

## Phase 6 — evaluation

```bash
.venv/bin/aml benchmark --dataset HI-Small              # measured vs published F1
.venv/bin/aml case-set  --dataset HI-Small --size 20    # stratified evaluation set
.venv/bin/aml evaluate  --dataset HI-Small --limit 3    # run it through the agent
```

### The evaluation population

| stratum | count | in the case set |
|---|---:|---|
| true positive (alerted, laundering) | 1,561 | over-sampled |
| false positive (alerted, not laundering) | 4,048 | over-sampled |
| **missed positive** (laundering, never alerted) | **663** | **diagnostic set — cannot be investigated** |
| true negative | 350,191 | — |

True population prevalence **0.6239%**. Missed positives are *held and counted*, not dropped:
no investigation can start from an account that was never alerted, and silently excluding them
would make the investigation metrics describe only what detection happened to catch. The implied
alert recall (1,561 / 2,224 = 70.2%) matches the account-level recall measured in Phase 2.

True positives are deliberately over-sampled 50/50 — a natural 20-case sample might contain two.
The strategy, population counts, realised proportions and true prevalence are all written into
the case-set JSON, so a sample metric cannot be mistaken for a population one.

### ESCR

Micro (pooled claims) and macro (mean per-case rate) are **always reported together** — one
alone hides which you are reading. Cases with no verifiable claims are excluded from macro
rather than averaged in as 100%.

ESCR is gameable in two directions, so these sit beside it: claims per case including the
minimum (an agent that said almost nothing in one case), and absolute counts of unsupported and
contradicted claims (a good rate still hiding material errors).

**Intervals resample cases, not claims.** Claims within a case share evidence, a prompt and one
model call, so they are not independent draws; a claim-level bootstrap would be several times
too narrow. Below five cases, no interval is claimed.

### Acceptance targets

An unmeasured target reports `not_measured`, **never a pass** — an acceptance table that counts
absences as passes asserts things nobody checked. Two targets are true *by construction* before
human review (nothing is approved yet), and the run note says so rather than claiming them.

### Benchmark comparison is hedged in code

`is_like_for_like` is false whenever a protocol deviation is recorded, and four standing
deviations always apply here. Measured HI-Small F1 (lightgbm 66.19, xgboost 66.01) sits above
the paper's best published figure (GFP + XGBoost, 63.23 ± 0.17) — and the comparison object
refuses to present that as a result, because the features, split boundaries, hyperparameters,
seed count and scoring protocol all differ.

### Deliberate deviation: 20 cases, not 200

Plan §5.3 proposes ~200 cases. At 11–20 min each on CPU-bound inference that is 40–65 hours,
before the human-adjudicated claim annotation the plan also asks for. The sampler and harness
take any size; only the default is smaller, and sample size travels with interval width. The
deterministic gates need no annotation, so those measurements hold at any size — only
qualitative judgement is sample-limited.

## Phase 7 — dashboard and deployment

```bash
make demo            # miniature synthetic release — no 475 MB download
make dashboard       # Streamlit on 127.0.0.1
make offline-check   # prove the pipeline runs with the network blocked
docker compose up    # dashboard + ollama, both bound to localhost
```

Six panels: alert queue, transaction network, evidence explorer, case review, model
performance, agent observability.

**All logic lives outside Streamlit.** Streamlit code can't be unit tested, so
`dashboard/app.py` arranges widgets and everything behind it is in `aml.dashboard` with tests.

**The review panel writes no status itself.** It validates a submission and resumes the paused
graph with `Command(resume=...)`, so the decision travels through the same node a CLI resume
uses — a test asserts by source inspection that no `review_status` assignment exists there. It
refuses three things before the graph is touched: an unrecognised decision, a case that isn't
`awaiting_review`, and a submission with **no reviewer name** — an approval with nobody
accountable for it is exactly what this gate exists to prevent.

Panels render empty rather than raising when artifacts are missing, so the dashboard opens on a
fresh clone. An un-investigated alert is labelled `not investigated`, never left null.

### Offline operation is tested, not asserted

`scripts/offline_check.py` refuses any non-local socket, then runs ingest → features → validate
→ split → train → alerts. Anything reaching for the network fails loudly instead of silently
succeeding because the machine happens to be online. Local sockets stay open — Ollama and MCP
stdio are local services.

### What's optional

The CLI works without either service. `ollama` is needed only for `aml investigate` and the
dashboard's review action; detection, features, alerts and evaluation run without it. The
dashboard is a viewer over a CLI-driven pipeline. Everything binds to `127.0.0.1`, and model
weights live in a named volume so a rebuild doesn't re-download 5 GB.

### The demo release is not data

2% laundering (twenty times HI-Small's rate) and a trivially learnable pattern — demo test F1 is
1.0000. Deliberate, and stated in the command's own output: it exists to prove the pipeline
runs. No measurement from it means anything.

## Development

```bash
.venv/bin/python -m pytest      # 484 fast tests
.venv/bin/python -m pytest -m slow  # 14 real-data / realistic-imbalance audits
.venv/bin/ruff check src tests dashboard scripts
```
