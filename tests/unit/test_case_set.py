"""Sampling a reproducible, stratified evaluation case set."""

import polars as pl
import pytest

from aml.evaluation.case_set import (
    STRATA,
    build_case_set,
    stratify_account_windows,
)


def _alerts(n_alerted: int = 40) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "account_id": [f"A{i}" for i in range(n_alerted)],
            "window_index": [0] * n_alerted,
            "alert_score": [0.5 + 0.01 * (i % 50) for i in range(n_alerted)],
            "scored_transaction_count": [5 + i % 7 for i in range(n_alerted)],
            "window_start": [None] * n_alerted,
            "window_end": [None] * n_alerted,
            "transaction_ids": [[f"T{i}"] for i in range(n_alerted)],
        }
    )


def _labels(n_total: int = 60, positives: set[int] | None = None) -> pl.DataFrame:
    positives = positives if positives is not None else {0, 1, 2, 3, 45, 46}
    return pl.DataFrame(
        {
            "account_id": [f"A{i}" for i in range(n_total)],
            "window_index": [0] * n_total,
            "is_laundering_account": pl.Series(
                [1 if i in positives else 0 for i in range(n_total)], dtype=pl.Int8
            ),
            "laundering_transaction_count": [1 if i in positives else 0 for i in range(n_total)],
        }
    )


# --- stratification ---------------------------------------------------------


def test_every_account_window_lands_in_exactly_one_stratum():
    strata = stratify_account_windows(_alerts(), _labels())
    assert set(strata["stratum"].unique()) <= set(STRATA)
    assert strata.select("account_id", "window_index").is_unique().all()


def test_an_alerted_positive_is_a_true_positive():
    strata = stratify_account_windows(_alerts(), _labels())
    row = strata.filter(pl.col("account_id") == "A0").to_dicts()[0]
    assert row["stratum"] == "true_positive"


def test_an_alerted_negative_is_a_false_positive():
    strata = stratify_account_windows(_alerts(), _labels())
    row = strata.filter(pl.col("account_id") == "A10").to_dicts()[0]
    assert row["stratum"] == "false_positive"


def test_an_unalerted_positive_is_a_missed_positive():
    """A0..A39 are alerted; A45 is positive and not alerted."""
    strata = stratify_account_windows(_alerts(), _labels())
    row = strata.filter(pl.col("account_id") == "A45").to_dicts()[0]
    assert row["stratum"] == "missed_positive"


def test_an_unalerted_negative_is_a_true_negative():
    strata = stratify_account_windows(_alerts(), _labels())
    row = strata.filter(pl.col("account_id") == "A50").to_dicts()[0]
    assert row["stratum"] == "true_negative"


# --- case set ---------------------------------------------------------------


def test_the_case_set_is_reproducible_for_a_fixed_seed():
    first = build_case_set(_alerts(), _labels(), size=10, seed=7)
    second = build_case_set(_alerts(), _labels(), size=10, seed=7)
    assert first.cases.equals(second.cases)


def test_a_different_seed_gives_a_different_sample():
    first = build_case_set(_alerts(), _labels(), size=10, seed=1)
    second = build_case_set(_alerts(), _labels(), size=10, seed=2)
    assert not first.cases.equals(second.cases)


def test_missed_positives_are_a_separate_diagnostic_set_not_silent_exclusions():
    """Plan 5.3: do not silently exclude detection failures from evaluation."""
    case_set = build_case_set(_alerts(), _labels(), size=10, seed=0)
    assert case_set.diagnostic.height > 0
    assert set(case_set.diagnostic["stratum"].unique()) == {"missed_positive"}
    # And they are not mixed into the investigable cases.
    assert "missed_positive" not in set(case_set.cases["stratum"].unique())


def test_investigable_cases_are_only_alerted_account_windows():
    """An investigation starts from an alert, so an unalerted window has none."""
    case_set = build_case_set(_alerts(), _labels(), size=10, seed=0)
    assert set(case_set.cases["stratum"].unique()) <= {"true_positive", "false_positive"}


def test_both_alerted_strata_are_represented():
    case_set = build_case_set(_alerts(), _labels(), size=8, seed=0)
    assert set(case_set.cases["stratum"].unique()) == {"true_positive", "false_positive"}


def test_the_sample_records_its_own_strategy_and_prevalence():
    """Plan 5.3: record sampling strategy, prevalence, exclusions."""
    case_set = build_case_set(_alerts(), _labels(), size=10, seed=3)
    assert case_set.strategy["seed"] == 3
    assert case_set.strategy["requested_size"] == 10
    assert case_set.population["true_positive"] > 0
    assert case_set.population["false_positive"] > 0
    assert 0 < case_set.population_prevalence < 1


def test_sampled_proportions_are_recorded_so_metrics_are_not_misread():
    """Deliberate stratification means unweighted metrics are not the deployment
    population; the proportions must travel with the set (plan 5.3).
    """
    case_set = build_case_set(_alerts(), _labels(), size=10, seed=0)
    assert set(case_set.sampled_proportions) == {"true_positive", "false_positive"}
    assert sum(case_set.sampled_proportions.values()) == pytest.approx(1.0)
    assert case_set.strategy["stratified"] is True


def test_asking_for_more_cases_than_exist_returns_what_exists():
    case_set = build_case_set(_alerts(n_alerted=6), _labels(), size=100, seed=0)
    assert case_set.cases.height == 6
    assert case_set.strategy["requested_size"] == 100
    assert case_set.strategy["actual_size"] == 6


def test_case_ids_are_assigned_and_unique():
    case_set = build_case_set(_alerts(), _labels(), size=10, seed=0)
    assert case_set.cases["case_id"].n_unique() == case_set.cases.height
    assert all(cid.startswith("EVAL-") for cid in case_set.cases["case_id"])


def test_a_case_set_with_no_positives_at_all_is_refused():
    """Nothing can be measured about detection quality on such a set."""
    with pytest.raises(ValueError, match="positive"):
        build_case_set(_alerts(), _labels(positives=set()), size=10, seed=0)


# --- regression from the first real evaluation run --------------------------


def test_limiting_a_case_set_keeps_the_strata_balanced():
    """Found by running it: the case set is sorted by alert score, so taking the
    head took three true positives from a balanced 10/10 set and the run
    measured one stratum only.
    """
    from aml.evaluation.case_set import take_balanced_subset

    case_set = build_case_set(_alerts(), _labels(), size=20, seed=0)
    subset = take_balanced_subset(case_set.cases, 4)
    counts = dict(subset["stratum"].value_counts().iter_rows())
    assert counts == {"true_positive": 2, "false_positive": 2}


def test_an_odd_limit_splits_as_evenly_as_it_can():
    from aml.evaluation.case_set import take_balanced_subset

    case_set = build_case_set(_alerts(), _labels(), size=20, seed=0)
    subset = take_balanced_subset(case_set.cases, 3)
    assert subset.height == 3
    assert len(set(subset["stratum"])) == 2


def test_a_limit_at_or_above_the_set_size_returns_everything():
    from aml.evaluation.case_set import take_balanced_subset

    case_set = build_case_set(_alerts(), _labels(), size=20, seed=0)
    assert take_balanced_subset(case_set.cases, 100).height == case_set.cases.height
    assert take_balanced_subset(case_set.cases, 0).height == case_set.cases.height


def test_the_subset_takes_the_highest_scoring_of_each_stratum():
    """Within a stratum, the most urgent cases are still the ones to run."""
    from aml.evaluation.case_set import take_balanced_subset

    case_set = build_case_set(_alerts(), _labels(), size=20, seed=0)
    subset = take_balanced_subset(case_set.cases, 2)
    for stratum in ("true_positive", "false_positive"):
        full = case_set.cases.filter(pl.col("stratum") == stratum)
        chosen = subset.filter(pl.col("stratum") == stratum)
        assert chosen["alert_score"][0] == full["alert_score"].max()
