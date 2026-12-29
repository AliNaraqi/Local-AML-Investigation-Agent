"""The investigation service: queries plus the evidence ledger, case-scoped.

This sits between the MCP tool definitions and the data. Every call does three
things in a fixed order — enforce the case scope, run a deterministic query,
record the result as citable evidence — so a tool function in ``server.py`` is
a thin signature over one method here and contains no logic of its own. That
keeps the enforcement in one testable place rather than repeated across nine
tool bodies.

A failed call writes an **error** record and re-raises. The agent therefore
cannot distinguish "the tool returned nothing" from "the tool was never called"
by inventing the difference: both leave a trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from aml.evidence.ledger import EvidenceLedger, EvidenceRecord
from aml.mcp_server.policy import POLICY_TOPICS, get_policy
from aml.mcp_server.queries import CaseScope, EvidenceQueries, QueryLimits


@dataclass(frozen=True)
class CaseRegistration:
    """An investigation's permitted scope, fixed when the case is opened."""

    case_id: str
    account_id: str
    window_start: datetime
    window_end: datetime
    alert_score: float | None = None
    model_name: str | None = None
    triggering_transaction_ids: tuple[str, ...] = ()

    def to_scope(self) -> CaseScope:
        return CaseScope(
            case_id=self.case_id,
            account_id=self.account_id,
            window_start=self.window_start,
            window_end=self.window_end,
        )


class InvestigationService:
    """Case-scoped, evidence-recording access to investigation data."""

    def __init__(
        self,
        dataset_dir: Path,
        ledger: EvidenceLedger,
        dataset_version: str | None = None,
        limits: QueryLimits | None = None,
        model_path: Path | None = None,
    ):
        self.queries = EvidenceQueries(dataset_dir, limits=limits)
        self.ledger = ledger
        self.dataset_version = dataset_version or Path(dataset_dir).name
        self.model_path = Path(model_path) if model_path else None
        self._model = None
        self._cases: dict[str, CaseRegistration] = {}

    # --- case lifecycle -----------------------------------------------------

    def register_case(self, registration: CaseRegistration) -> CaseRegistration:
        """Open a case and fix its scope. Re-registering a case id is refused."""
        if registration.case_id in self._cases:
            raise ValueError(f"case {registration.case_id} is already registered")
        self._cases[registration.case_id] = registration
        return registration

    def _scope_for(self, case_id: str) -> CaseScope:
        """Resolve a case id to its scope, or refuse.

        This is the authorization check. It runs before every retrieval and is
        the reason a tool argument cannot widen what a case can see: the account
        and window come from the registration, never from the call.
        """
        if case_id not in self._cases:
            raise PermissionError(
                f"case {case_id} is not registered; a case must be opened before "
                "evidence can be retrieved"
            )
        return self._cases[case_id].to_scope()

    def case(self, case_id: str) -> CaseRegistration:
        if case_id not in self._cases:
            raise PermissionError(f"case {case_id} is not registered")
        return self._cases[case_id]

    # --- recording ----------------------------------------------------------

    def _run(
        self,
        case_id: str,
        tool: str,
        source: str,
        parameters: dict[str, Any],
        operation,
        transaction_ids_from=None,
    ) -> EvidenceRecord:
        """Run one retrieval and record it, successful or not."""
        scope = self._scope_for(case_id)
        recorded_parameters = {**scope.as_parameters(), **parameters}
        try:
            result = operation(scope)
        except Exception as exc:
            self.ledger.record_error(
                case_id=case_id,
                tool=tool,
                source=source,
                parameters=recorded_parameters,
                error=f"{type(exc).__name__}: {exc}",
                dataset_version=self.dataset_version,
            )
            raise
        return self.ledger.record(
            case_id=case_id,
            tool=tool,
            source=source,
            parameters=recorded_parameters,
            result=result,
            transaction_ids=(transaction_ids_from(result) if transaction_ids_from else None),
            dataset_version=self.dataset_version,
            as_of=scope.window_end,
        )

    # --- tools --------------------------------------------------------------

    def get_account_profile(self, case_id: str) -> EvidenceRecord:
        return self._run(
            case_id, "get_account_profile", "accounts", {}, self.queries.get_account_profile
        )

    def get_transactions(self, case_id: str, max_rows: int = 100) -> EvidenceRecord:
        limits = QueryLimits(max_rows=max_rows)
        return self._run(
            case_id,
            "get_transactions",
            "transactions",
            {"max_rows": max_rows},
            lambda scope: self.queries.get_transactions(scope, limits=limits),
            transaction_ids_from=lambda r: [row["transaction_id"] for row in r["rows"]],
        )

    def get_transaction_summary(self, case_id: str) -> EvidenceRecord:
        return self._run(
            case_id,
            "get_transaction_summary",
            "transactions",
            {},
            self.queries.get_transaction_summary,
            transaction_ids_from=lambda r: r["transaction_ids"],
        )

    def get_counterparties(self, case_id: str, max_rows: int = 100) -> EvidenceRecord:
        limits = QueryLimits(max_rows=max_rows)
        return self._run(
            case_id,
            "get_counterparties",
            "transactions",
            {"max_rows": max_rows},
            lambda scope: self.queries.get_counterparties(scope, limits=limits),
        )

    def get_account_network(
        self, case_id: str, hops: int = 1, max_nodes: int = 100
    ) -> EvidenceRecord:
        limits = QueryLimits(max_nodes=max_nodes)
        return self._run(
            case_id,
            "get_account_network",
            "transactions",
            {"hops": hops, "max_nodes": max_nodes},
            lambda scope: self.queries.get_account_network(scope, hops=hops, limits=limits),
        )

    def analyze_behavior(self, case_id: str) -> EvidenceRecord:
        return self._run(
            case_id, "analyze_behavior", "transactions", {}, self.queries.analyze_behavior
        )

    def retrieve_policy(self, case_id: str, topic: str) -> EvidenceRecord:
        return self._run(
            case_id,
            "retrieve_policy",
            "policy",
            {"topic": topic},
            lambda _scope: _policy_result(topic),
        )

    def get_model_explanation(
        self, case_id: str, transaction_id: str, top_n: int = 10
    ) -> EvidenceRecord:
        """The model's score for one in-scope transaction, and why.

        Scope is checked against the transaction before anything is loaded:
        transaction ids are predictable, so accepting one unchecked would be a
        way around every other scope restriction.
        """
        return self._run(
            case_id,
            "get_model_explanation",
            "model",
            {"transaction_id": transaction_id, "top_n": top_n},
            lambda scope: self._explain(scope, transaction_id, top_n),
            transaction_ids_from=lambda _r: [transaction_id],
        )

    def _explain(self, scope: CaseScope, transaction_id: str, top_n: int) -> dict:
        import numpy as np

        from aml.detection.explain import explain_rows, load_bundle

        if self.model_path is None:
            raise FileNotFoundError(
                "no model configured for this server; start it with --model-path"
            )
        row = self.queries.get_feature_row(scope, transaction_id)

        if self._model is None:
            self._model = load_bundle(self.model_path)
        bundle = self._model
        if not bundle.feature_names:
            raise ValueError(
                f"{self.model_path} was saved without its feature encoding; "
                "retrain with `aml train` so explanations describe the model's "
                "real input rather than a guess at it"
            )

        # Rebuild the row exactly as training encoded it, reading the ordering
        # from the model itself rather than re-deriving it here.
        values = np.array(
            [[_encoded(row, name, bundle.categories) for name in bundle.feature_names]],
            dtype=np.float32,
        )
        score = float(bundle.model.predict_scores(values)[0])
        explanation = explain_rows(
            bundle.model, values, bundle.feature_names, top_n=top_n
        )[0]
        return {
            "transaction_id": transaction_id,
            "model": bundle.name,
            "model_path": str(self.model_path),
            "score": score,
            "log_odds": explanation.margin,
            "baseline_log_odds": explanation.base_value,
            "contributions": [
                {
                    "feature": c.feature,
                    "shap_value": c.value,
                    "feature_value": c.feature_value,
                    "feature_value_text": c.describe_value(),
                    "effect": c.direction,
                }
                for c in explanation.contributions
            ],
            "note": (
                "A high score is a prioritisation signal produced by a model trained "
                "on synthetic labels. It is not evidence of criminal intent."
            ),
        }

    def get_evidence(self, case_id: str, evidence_id: str) -> EvidenceRecord:
        """Re-read a previously recorded result, within this case only.

        Deliberately does not itself create a new record: re-reading evidence is
        not a new retrieval, and recording it would inflate the ledger and the
        claim-verification denominator with duplicates.
        """
        self._scope_for(case_id)
        return self.ledger.get(evidence_id, case_id=case_id)


def _encoded(row: dict, feature_name: str, categories: dict[str, list[str]]) -> float:
    """One feature's value for one row, under the training encoding.

    Indicator features are named ``column=value``; everything else is read
    straight from the feature row. A missing value becomes NaN, which the tree
    models consume natively.
    """
    import numpy as np

    if "=" in feature_name:
        column, _, value = feature_name.partition("=")
        if column in categories:
            return 1.0 if row.get(column) == value else 0.0
    raw = row.get(feature_name)
    return np.nan if raw is None else float(raw)


def _policy_result(topic: str) -> dict:
    policy = get_policy(topic)
    return {
        "topic": policy.topic,
        "title": policy.title,
        "version": policy.version,
        "body": policy.body,
        "available_topics": list(POLICY_TOPICS),
    }
