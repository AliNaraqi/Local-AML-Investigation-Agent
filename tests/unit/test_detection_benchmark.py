"""The published-benchmark comparison."""

import pytest

from aml.evaluation.detection import (
    PUBLISHED_F1,
    STANDING_DEVIATIONS,
    compare_to_published,
)


def test_the_published_figures_match_the_paper():
    """Table 2, HI-Small, GFP + XGBoost."""
    assert PUBLISHED_F1["HI-Small"]["GFP + XGBoost"] == (63.23, 0.17)
    assert PUBLISHED_F1["LI-Small"]["GFP + XGBoost"] == (27.30, 0.33)


def test_a_comparison_is_never_like_for_like_by_default():
    """The standing deviations always apply to this project's results."""
    comparison = compare_to_published("HI-Small", {"xgboost": 0.6601})
    assert not comparison.is_like_for_like
    assert len(comparison.deviations) == len(STANDING_DEVIATIONS)


def test_the_interpretation_warns_against_direct_comparison():
    text = compare_to_published("HI-Small", {"xgboost": 0.6601}).interpretation()
    assert "NOT directly comparable" in text
    assert "not as a benchmark result" in text


def test_the_standing_deviations_name_the_feature_difference():
    joined = " ".join(STANDING_DEVIATIONS).lower()
    assert "graph feature preprocessor" in joined
    assert "single seed" in joined


def test_fractions_and_percentages_are_both_accepted():
    rows = compare_to_published("HI-Small", {"xgboost": 0.6601}).rows()
    measured = next(r for r in rows if r["model"] == "xgboost")
    assert measured["f1_percent"] == pytest.approx(66.01)


def test_measured_rows_carry_no_standard_deviation():
    """A single seed has no spread, and inventing one would be a lie."""
    rows = compare_to_published("HI-Small", {"xgboost": 0.6601}).rows()
    assert next(r for r in rows if r["model"] == "xgboost")["f1_sd"] is None


def test_published_rows_keep_their_spread():
    rows = compare_to_published("HI-Small", {}).rows()
    gfp = next(r for r in rows if r["model"] == "GFP + XGBoost")
    assert gfp["f1_sd"] == 0.17


def test_the_best_published_result_is_identified():
    name, mean, sd = compare_to_published("HI-Small", {}).best_published
    assert name == "GFP + XGBoost"
    assert mean == 63.23


def test_published_and_measured_rows_are_labelled_by_source():
    rows = compare_to_published("HI-Small", {"xgboost": 0.6601}).rows()
    sources = {r["source"] for r in rows}
    assert any("published" in s for s in sources)
    assert any("measured" in s for s in sources)


def test_extra_deviations_are_recorded_alongside_the_standing_ones():
    comparison = compare_to_published(
        "HI-Small", {"xgboost": 0.66}, extra_deviations=("Trained on a subsample.",)
    )
    assert "Trained on a subsample." in comparison.deviations
    assert len(comparison.deviations) == len(STANDING_DEVIATIONS) + 1


def test_an_unknown_dataset_is_refused():
    with pytest.raises(ValueError, match="HI-Small"):
        compare_to_published("HI-Enormous", {})


def test_the_comparison_serialises_with_its_caveats_attached():
    payload = compare_to_published("HI-Small", {"xgboost": 0.6601}).to_dict()
    assert payload["is_like_for_like"] is False
    assert payload["deviations"]
    assert "NOT directly comparable" in payload["interpretation"]
