"""A rule-based baseline.

It tries the standard advice for the columns in the WHERE clause and uses the
same gate as the agent. A model is only worth its cost if it beats this.
"""

from __future__ import annotations

from collections.abc import Iterable

from .sandbox import Candidate
from .sqlsafety import tokenize


def filter_columns(sql: str, columns: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return the columns compared for equality and those compared by range."""
    known = set(columns)
    tokens = [token for token in tokenize(sql) if token.kind != "space"]
    equal: list[str] = []
    ranged: list[str] = []
    for token, following in zip(tokens, tokens[1:], strict=False):
        if token.kind != "word" or token.text not in known:
            continue
        if following.text == "=" or following.name == "in":
            target = equal
        elif following.text in "<>" or following.name == "between":
            target = ranged
        else:
            continue
        if token.text not in target:
            target.append(token.text)
    return equal, [column for column in ranged if column not in equal]


def candidates(sql: str, columns: list[str], sorting_key: str) -> list[Candidate]:
    equal, ranged = filter_columns(sql, columns)
    key = [column for column in equal + ranged if column != sorting_key]
    if not key:
        return []
    joined = ", ".join(key)
    options = [
        Candidate(
            rationale=f"Skip index on the filter column {key[0]}",
            index_expression=key[0],
            index_type="bloom_filter(0.01)" if key[0] in equal else "minmax",
        ),
        Candidate(
            rationale=f"Projection sorted by the filter columns {joined}",
            projection=f"SELECT * ORDER BY {joined}",
        ),
        Candidate(
            rationale=f"Sort the table by the filter columns {joined}",
            order_by=f"{joined}, {sorting_key}" if sorting_key else joined,
        ),
    ]
    return options
