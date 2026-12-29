"""A tiny synthetic release, so the pipeline runs without the real archive.

The real HI-Small download is 475 MB and the full AMLworld archive is tens of
gigabytes. Someone evaluating this project should be able to see every stage
work in under a minute, so this generates a miniature release in the same CSV
format — same header quirks included, duplicate ``Account`` column and all — and
the normal commands then run against it unchanged.

It is **not** a sample of the real data and is not usable for any measurement:
the laundering pattern is crude and deliberately learnable. Its only job is to
prove the plumbing.
"""

from __future__ import annotations

import random
from pathlib import Path

#: Kept small enough that ingest, features, training and alerting all finish in
#: seconds, but large enough that every split holds both classes.
DEFAULT_TRANSACTIONS = 6_000
DEFAULT_ACCOUNTS = 300

#: Share of transactions that are laundering. Far above HI-Small's 0.1% on
#: purpose: a realistic rate at this size gives single-digit positives and a
#: split with none at all, which no threshold can be chosen on. The demo is for
#: proving the pipeline runs, not for measuring anything.
DEFAULT_LAUNDERING_RATE = 0.02

_CURRENCIES = ("US Dollar", "Euro", "Yuan", "Bitcoin")
_FORMATS = ("ACH", "Cheque", "Wire", "Credit Card", "Cash")

_TRANS_HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
_ACCOUNT_HEADER = "Bank Name,Bank ID,Account Number,Entity ID,Entity Name"


def _account_number(index: int) -> str:
    return f"8{index:08X}"


def generate_demo_release(
    out_dir: Path,
    dataset: str = "HI-Small",
    transactions: int = DEFAULT_TRANSACTIONS,
    accounts: int = DEFAULT_ACCOUNTS,
    seed: int = 0,
    laundering_rate: float = DEFAULT_LAUNDERING_RATE,
) -> Path:
    """Write a miniature release and return the directory holding it.

    The laundering count is *planted*, not left to chance. Relying on two random
    accounts both landing in a small ring gives a positive rate that collapses
    as the release shrinks — at 3,000 transactions it produced three positives
    and a test split with none, which nothing can be thresholded on.
    """
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    banks = [rng.randrange(1, 40_000) for _ in range(max(accounts // 10, 2))]
    account_rows = []
    for index in range(accounts):
        bank = banks[index % len(banks)]
        account_rows.append(
            f"Demo Bank #{bank},{bank},{_account_number(index)},"
            f"{80_000_000 + index:X},Corporation #{index}"
        )
    (out_dir / f"{dataset}_accounts.csv").write_text(
        _ACCOUNT_HEADER + "\n" + "\n".join(account_rows) + "\n"
    )

    # A small ring of accounts that moves unusually large amounts by ACH: crude,
    # obvious, and enough for a model to find in seconds.
    ring = sorted(rng.sample(range(accounts), k=max(accounts // 25, 3)))

    # Spread the planted laundering evenly over the window so every
    # chronological split receives some. Clustering them would leave a split
    # with no positives, which is the failure this replaces.
    laundering_count = max(int(transactions * laundering_rate), 3)
    step = max(transactions // laundering_count, 1)
    laundering_indices = {i * step for i in range(laundering_count) if i * step < transactions}

    rows, pattern_lines = [], []
    minutes_per_day = 24 * 60

    for index in range(transactions):
        day = 1 + index * 18 // transactions
        minute = rng.randrange(minutes_per_day)
        laundering = int(index in laundering_indices)
        if laundering:
            sender, receiver = rng.sample(ring, k=2)
        else:
            sender = rng.randrange(accounts)
            receiver = rng.randrange(accounts)

        amount = (
            round(rng.uniform(80_000, 900_000), 2)
            if laundering
            else round(rng.uniform(5, 4_000), 2)
        )
        currency = "US Dollar" if laundering else rng.choice(_CURRENCIES)
        payment_format = "ACH" if laundering else rng.choice(_FORMATS)
        line = (
            f"2022/09/{day:02d} {minute // 60:02d}:{minute % 60:02d},"
            f"{banks[sender % len(banks)]},{_account_number(sender)},"
            f"{banks[receiver % len(banks)]},{_account_number(receiver)},"
            f"{amount:.2f},{currency},{amount:.2f},{currency},"
            f"{payment_format},{laundering}"
        )
        rows.append(line)
        if laundering:
            pattern_lines.append(line)

    (out_dir / f"{dataset}_Trans.csv").write_text(
        _TRANS_HEADER + "\n" + "\n".join(rows) + "\n"
    )

    # One attempt block, in the real file's format, so the pattern parser has
    # something to read.
    patterns = ["BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Demo ring"]
    patterns += pattern_lines[:200]
    patterns.append("END LAUNDERING ATTEMPT - FAN-OUT")
    (out_dir / f"{dataset}_Patterns.txt").write_text("\n".join(patterns) + "\n")

    return out_dir
