"""Registry of the AMLworld releases this project can ingest."""

from __future__ import annotations

from dataclasses import dataclass

#: Width of the zero-padded row index inside a transaction id.
#:
#: Padding is cosmetic, not semantic: ids stay unique past this width because
#: the row index is never truncated. What it buys is that id order matches row
#: order lexicographically, which holds for every release up to 99,999,999 rows
#: — the Small and Medium releases comfortably, but NOT HI-Large or LI-Large
#: (~179M and ~176M rows), whose ids simply run to nine digits and no longer
#: sort lexicographically. Widen this before relying on sorted ids there, and
#: re-ingest: changing it renames every transaction id.
ROW_ID_WIDTH = 8


@dataclass(frozen=True)
class Dataset:
    """One AMLworld release and the raw files it ships."""

    name: str
    transactions_csv: str
    accounts_csv: str
    patterns_txt: str

    @property
    def slug(self) -> str:
        return self.name.lower().replace("-", "_")


def _release(name: str) -> Dataset:
    return Dataset(
        name=name,
        transactions_csv=f"{name}_Trans.csv",
        accounts_csv=f"{name}_accounts.csv",
        patterns_txt=f"{name}_Patterns.txt",
    )


DATASETS: dict[str, Dataset] = {
    name: _release(name)
    for name in ("HI-Small", "LI-Small", "HI-Medium", "LI-Medium", "HI-Large", "LI-Large")
}


def get_dataset(name: str) -> Dataset:
    """Look up a release by name, raising a helpful error for typos."""
    try:
        return DATASETS[name]
    except KeyError:
        known = ", ".join(sorted(DATASETS))
        raise ValueError(f"unknown dataset {name!r}; known datasets: {known}") from None
