"""The read-only evidence query layer and its bounds."""

from datetime import datetime
from pathlib import Path

import pytest

from aml.features.build import build_features
from aml.ingestion.accounts import ingest_accounts
from aml.ingestion.transactions import ingest_transactions
from aml.mcp_server.queries import CaseScope, EvidenceQueries, QueryLimits


@pytest.fixture
def queries(raw_dir: Path, out_dir: Path) -> EvidenceQueries:
    ingest_transactions(raw_dir, out_dir, dataset="HI-Small")
    ingest_accounts(raw_dir, out_dir, dataset="HI-Small")
    build_features(out_dir / "HI-Small")
    return EvidenceQueries(out_dir / "HI-Small")


@pytest.fixture
def scope() -> CaseScope:
    return CaseScope(
        case_id="CASE-001",
        account_id="21174:800737690",
        window_start=datetime(2022, 9, 1),
        window_end=datetime(2022, 9, 8),
    )


# --- isolation --------------------------------------------------------------


def test_the_query_layer_cannot_see_the_label_table(queries: EvidenceQueries):
    """The whole point of Phase 1's sibling directories: no path reaches labels."""
    registered = queries.registered_sources()
    assert "transactions" in registered
    assert not any("label" in name.lower() for name in registered)
    assert not any("pattern" in name.lower() for name in registered)


def test_no_registered_view_exposes_a_ground_truth_column(queries: EvidenceQueries):
    for source in queries.registered_sources():
        columns = queries.columns_of(source)
        assert not any(
            marker in c.lower()
            for c in columns
            for marker in ("launder", "label", "typology", "illicit")
        ), source


def test_arbitrary_sql_is_not_reachable(queries: EvidenceQueries):
    assert not hasattr(queries, "execute_sql")
    assert not hasattr(queries, "query")


# --- account profile --------------------------------------------------------


def test_account_profile_returns_available_metadata(queries, scope):
    profile = queries.get_account_profile(scope)
    assert profile["account_id"] == "21174:800737690"
    assert profile["bank_name"] == "Portugal Bank #4507"
    assert profile["entity_name"] == "Sole Proprietorship #50438"


def test_account_profile_names_the_fields_the_dataset_does_not_have(queries, scope):
    """Plan section 9: record missing fields, never invent identities."""
    profile = queries.get_account_profile(scope)
    assert "unavailable_fields" in profile
    assert "beneficial_ownership" in profile["unavailable_fields"]
    assert "kyc_status" in profile["unavailable_fields"]


def test_an_unknown_account_is_an_explicit_absence(queries):
    unknown = CaseScope(
        case_id="CASE-002",
        account_id="99999:DEADBEEF",
        window_start=datetime(2022, 9, 1),
        window_end=datetime(2022, 9, 8),
    )
    profile = queries.get_account_profile(unknown)
    assert profile["found"] is False


# --- transactions -----------------------------------------------------------


def test_transactions_are_restricted_to_the_case_account(queries, scope):
    result = queries.get_transactions(scope)
    for row in result["rows"]:
        assert scope.account_id in (row["from_account_id"], row["to_account_id"])


def test_transactions_are_restricted_to_the_case_window(queries, scope):
    narrow = CaseScope(
        case_id="CASE-001",
        account_id="21174:800737690",
        window_start=datetime(2022, 9, 1),
        window_end=datetime(2022, 9, 2),
    )
    result = queries.get_transactions(narrow)
    for row in result["rows"]:
        assert narrow.window_start <= row["timestamp"] < narrow.window_end


def test_a_truncated_result_says_so_rather_than_looking_complete(queries, scope):
    """Silent truncation is how an agent concludes "only 2 transactions"."""
    limits = QueryLimits(max_rows=1)
    result = queries.get_transactions(scope, limits=limits)
    assert len(result["rows"]) == 1
    assert result["truncated"] is True
    assert result["total_matching"] > 1


def test_an_untruncated_result_is_marked_complete(queries, scope):
    result = queries.get_transactions(scope)
    assert result["truncated"] is False
    assert result["total_matching"] == len(result["rows"])


# --- deterministic summary --------------------------------------------------


def test_summary_totals_are_computed_per_currency(queries, scope):
    """Plan section 3: never sum across currencies."""
    summary = queries.get_transaction_summary(scope)
    assert "by_currency" in summary
    for entry in summary["by_currency"]:
        assert entry["currency"]
        assert entry["total_amount"] >= 0
    assert "total_amount" not in summary


def test_summary_counts_sent_and_received_separately(queries, scope):
    summary = queries.get_transaction_summary(scope)
    assert summary["sent_count"] == 2
    assert summary["received_count"] == 0
    assert summary["transaction_count"] == 2


def test_summary_lists_the_transaction_ids_it_counted(queries, scope):
    """A total nobody can re-derive is not evidence."""
    summary = queries.get_transaction_summary(scope)
    assert len(summary["transaction_ids"]) == summary["transaction_count"]


def test_summary_arithmetic_matches_the_transactions_it_cites(queries, scope):
    rows = queries.get_transactions(scope)["rows"]
    summary = queries.get_transaction_summary(scope)
    expected: dict[str, float] = {}
    for row in rows:
        if row["from_account_id"] == scope.account_id:
            expected[row["payment_currency"]] = (
                expected.get(row["payment_currency"], 0.0) + row["amount_paid"]
            )
    actual = {e["currency"]: e["sent_amount"] for e in summary["by_currency"]}
    for currency, total in expected.items():
        assert actual[currency] == pytest.approx(total)


# --- counterparties and network ---------------------------------------------


def test_counterparties_are_returned_with_direction_and_counts(queries, scope):
    result = queries.get_counterparties(scope)
    assert result["rows"]
    row = result["rows"][0]
    assert set(row) >= {"counterparty_id", "direction", "transaction_count"}


def test_network_expansion_is_bounded_by_hops(queries, scope):
    with pytest.raises(ValueError, match="hop"):
        queries.get_account_network(scope, hops=9)


def test_network_expansion_is_bounded_by_node_count(queries, scope):
    result = queries.get_account_network(scope, hops=1, limits=QueryLimits(max_nodes=1))
    assert len(result["nodes"]) <= 1
    assert result["truncated"] is True


def test_network_reports_its_own_bounds_as_coverage_limits(queries, scope):
    result = queries.get_account_network(scope, hops=1)
    assert result["coverage"]["hops"] == 1
    assert result["coverage"]["window_start"] == scope.window_start.isoformat()


# --- behaviour --------------------------------------------------------------


def test_behaviour_compares_the_window_with_prior_history(queries, scope):
    behaviour = queries.analyze_behavior(scope)
    assert "window" in behaviour and "prior" in behaviour
    assert behaviour["window"]["transaction_count"] >= 0


def test_behaviour_states_when_there_is_no_prior_history(queries, scope):
    """A 17.7-day dataset gives many accounts no usable baseline at all."""
    behaviour = queries.analyze_behavior(scope)
    assert "comparable" in behaviour
    if not behaviour["comparable"]:
        assert behaviour["reason"]


def test_summary_reports_self_transfers_so_the_side_counts_reconcile(queries, scope):
    """Found while running the ablation: a real case reported "36 transactions:
    29 sent and 21 received". The arithmetic is right — 14 transactions had the
    account on both sides — but a reader sees 29+21=50 and concludes the report
    is wrong.

    The summary now states the overlap, so any report drawn from it can explain
    the difference instead of looking broken.
    """
    summary = queries.get_transaction_summary(scope)
    assert "self_transfer_count" in summary
    assert (
        summary["sent_count"] + summary["received_count"] - summary["self_transfer_count"]
        == summary["transaction_count"]
    )


def test_the_summary_note_explains_the_side_counts(queries, scope):
    summary = queries.get_transaction_summary(scope)
    assert "both sides" in summary["note"] or "both parties" in summary["note"]
