"""Splitting a statement into independently verifiable claims."""

from aml.reporting.claims import split_into_atomic_claims


def test_a_simple_statement_is_already_atomic():
    assert split_into_atomic_claims("The account made 23 transactions.") == [
        "The account made 23 transactions."
    ]


def test_two_independent_clauses_joined_by_and_are_split():
    claims = split_into_atomic_claims(
        "The account made 23 transactions and the holder is a corporation."
    )
    assert claims == [
        "The account made 23 transactions.",
        "The holder is a corporation.",
    ]


def test_a_conjunction_inside_one_clause_is_not_split():
    """"16 sent and 7 received" is one quantity pair, not two sentences."""
    claims = split_into_atomic_claims("Of 23 transactions, 16 were sent and 7 received.")
    assert len(claims) == 1


def test_semicolons_separate_claims():
    claims = split_into_atomic_claims(
        "The account sent USD 10,133.71; it received funds from 5 counterparties."
    )
    assert len(claims) == 2
    assert "10,133.71" in claims[0]


def test_multiple_sentences_are_separated():
    claims = split_into_atomic_claims(
        "The account made 23 transactions. The holder is a corporation."
    )
    assert len(claims) == 2


def test_each_claim_keeps_its_own_figures():
    """Splitting must not move a figure into the wrong claim."""
    claims = split_into_atomic_claims(
        "The account sent USD 10,133.71 and the counterparty count was 5."
    )
    assert "10,133.71" in claims[0]
    assert "5" in claims[1]
    assert "10,133.71" not in claims[1]


def test_splitting_never_loses_content():
    statement = "The account made 23 transactions and reached 5 counterparties."
    joined = " ".join(split_into_atomic_claims(statement)).lower()
    for token in ("23", "5", "counterparties", "transactions"):
        assert token in joined


def test_an_empty_statement_yields_nothing():
    assert split_into_atomic_claims("") == []
    assert split_into_atomic_claims("   ") == []


def test_trailing_punctuation_is_normalised():
    assert split_into_atomic_claims("The account was active") == ["The account was active."]


def test_a_list_of_three_clauses_splits_into_three():
    claims = split_into_atomic_claims(
        "The account was opened by a corporation; it sent 16 payments; "
        "and it received 7 payments."
    )
    assert len(claims) == 3
