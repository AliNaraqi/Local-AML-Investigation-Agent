"""Deterministic verification of numbers in claims."""


from aml.reporting.numeric import (
    NumericCheck,
    check_numbers_against_evidence,
    collect_evidence_numbers,
    extract_claim_numbers,
)

SUMMARY = {
    "transaction_count": 23,
    "sent_count": 16,
    "received_count": 7,
    "by_currency": [
        {"currency": "US Dollar", "total_amount": 10133.71, "transaction_count": 23}
    ],
}


# --- extraction -------------------------------------------------------------


def test_plain_integers_are_extracted():
    assert extract_claim_numbers("There were 23 transactions.") == [23.0]


def test_thousands_separators_are_understood():
    assert extract_claim_numbers("The account sent USD 32,000.") == [32000.0]


def test_decimals_are_preserved():
    assert extract_claim_numbers("A total of 10,133.71 was sent.") == [10133.71]


def test_several_numbers_are_all_extracted():
    assert extract_claim_numbers("16 of 23 transactions were outgoing.") == [16.0, 23.0]


def test_dates_are_not_mistaken_for_quantities():
    """"2022-09-01" is a date, not three figures to verify."""
    assert extract_claim_numbers("The account was active from 2022-09-01.") == []


def test_iso_timestamps_are_not_mistaken_for_quantities():
    assert extract_claim_numbers("Activity began at 2022-09-08T16:13:00.") == []


def test_evidence_ids_are_not_mistaken_for_quantities():
    """A citation is not a figure the claim is asserting."""
    assert extract_claim_numbers("Per CASE-0000-E-002, activity was routine.") == []


def test_a_claim_with_no_numbers_yields_none():
    assert extract_claim_numbers("The account holder is a corporation.") == []


def test_percentages_are_extracted_as_their_number():
    assert extract_claim_numbers("70% of transactions were outgoing.") == [70.0]


# --- evidence numbers -------------------------------------------------------


def test_numbers_are_collected_from_nested_evidence():
    numbers = collect_evidence_numbers(SUMMARY)
    assert 23.0 in numbers
    assert 16.0 in numbers
    assert 10133.71 in numbers


def test_booleans_are_not_collected_as_numbers():
    """True would otherwise match a claim of "1"."""
    assert collect_evidence_numbers({"truncated": True, "comparable": False}) == set()


def test_numbers_inside_strings_are_collected():
    """Entity names and notes carry figures a claim may legitimately cite."""
    assert 1301.0 in collect_evidence_numbers({"entity_name": "Corporation #1301"})


# --- checking ---------------------------------------------------------------


def test_a_claim_whose_numbers_all_appear_passes():
    check = check_numbers_against_evidence("There were 23 transactions.", [SUMMARY])
    assert isinstance(check, NumericCheck)
    assert check.passed
    assert check.unmatched == []


def test_a_fabricated_figure_fails_the_check():
    """The failure mode this exists to catch."""
    check = check_numbers_against_evidence(
        "The account sent USD 5,000,000 offshore.", [SUMMARY]
    )
    assert not check.passed
    assert check.unmatched == [5_000_000.0]


def test_a_claim_with_no_numbers_is_not_a_numeric_claim():
    check = check_numbers_against_evidence("The holder is a corporation.", [SUMMARY])
    assert check.has_numbers is False
    assert check.passed  # nothing to contradict


def test_one_wrong_number_among_several_fails_the_whole_claim():
    check = check_numbers_against_evidence("16 of 99 transactions were sent.", [SUMMARY])
    assert not check.passed
    assert check.unmatched == [99.0]


def test_float_formatting_differences_still_match():
    """A report writing 10133.71 as 10,133.71 is the same figure."""
    assert check_numbers_against_evidence("USD 10,133.71 in total.", [SUMMARY]).passed


def test_rounding_in_the_report_is_tolerated_within_a_cent():
    assert check_numbers_against_evidence("USD 10,133.710 in total.", [SUMMARY]).passed


def test_a_rounded_figure_beyond_tolerance_fails():
    """"About 10,000" is not the figure the evidence gives, and a report that
    rounds a total must not have it silently accepted.
    """
    assert not check_numbers_against_evidence("USD 10,000 in total.", [SUMMARY]).passed


def test_numbers_may_come_from_any_cited_evidence_record():
    check = check_numbers_against_evidence(
        "5 counterparties across 23 transactions.",
        [SUMMARY, {"window": {"counterparty_count": 5}}],
    )
    assert check.passed


def test_the_reason_names_the_figure_that_could_not_be_found():
    check = check_numbers_against_evidence("The account sent USD 777.", [SUMMARY])
    assert "777" in check.reason


def test_no_evidence_means_nothing_can_be_verified():
    check = check_numbers_against_evidence("There were 23 transactions.", [])
    assert not check.passed
    assert check.unmatched == [23.0]


# --- regression from the first real Phase 5 run -----------------------------


def test_a_count_of_items_in_the_evidence_is_a_verifiable_figure():
    """Found on a real case: the model claimed "8 different currencies", which
    was *correct* — the evidence lists exactly 8 — but 8 appears nowhere as a
    value, only as the length of a list. The gate contradicted a true claim and
    the revise step deleted it from the report.

    Collection lengths are legitimate figures for a claim to assert, so they
    count as available evidence numbers.
    """
    evidence = {
        "by_currency": [
            {"currency": name, "total_amount": 1.0}
            for name in (
                "Rupee",
                "Brazil Real",
                "US Dollar",
                "Euro",
                "Yuan",
                "Shekel",
                "Swiss Franc",
                "Australian Dollar",
            )
        ]
    }
    check = check_numbers_against_evidence(
        "There are transactions involving 8 different currencies.", [evidence]
    )
    assert check.passed, check.reason


def test_collection_lengths_are_collected_as_numbers():
    numbers = collect_evidence_numbers({"transaction_ids": ["a", "b", "c"]})
    assert 3.0 in numbers


def test_a_nested_collection_contributes_its_own_length():
    numbers = collect_evidence_numbers(
        {"outer": [{"inner": [1, 2]}, {"inner": [3, 4, 5]}]}
    )
    assert 2.0 in numbers  # len(outer) and len(first inner)
    assert 3.0 in numbers  # len(second inner)


def test_a_fabricated_figure_is_still_caught_after_the_fix():
    """The widened evidence set must not blunt the gate's actual purpose."""
    check = check_numbers_against_evidence(
        "The account sent USD 5,000,000.", [SUMMARY]
    )
    assert not check.passed
    assert check.unmatched == [5_000_000.0]
