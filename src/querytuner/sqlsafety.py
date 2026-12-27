"""Checks on SQL written by the agent.

The agent never sends DDL. It sends a SELECT, or fragments that are placed in
DDL this package writes. Both are checked here before they reach ClickHouse.
This is a second line of defence: on a shared server, also use a database user
that can only read the source table and write to the sandbox databases.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .db import Database

_TOKEN = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:\\.|''|[^'\\])*')
    | (?P<quoted>`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\])*")
    | (?P<word>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<number>[0-9][A-Za-z0-9_.]*)
    | (?P<other>.)
    """,
    re.VERBOSE | re.DOTALL,
)

# These read nothing outside the query itself.
_HARMLESS_TABLE_FUNCTIONS = {
    "format",
    "generate_series",
    "generateseries",
    "null",
    "numbers",
    "numbers_mt",
    "values",
    "view",
    "zeros",
    "zeros_mt",
}
_INDEX_TYPE = re.compile(
    r"^(minmax|set\(\d+\)|bloom_filter(\(0?\.\d+\))?"
    r"|tokenbf_v1\(\d+, ?\d+, ?\d+\)|ngrambf_v1\(\d+, ?\d+, ?\d+, ?\d+\))$"
)


class UnsafeSql(ValueError):
    """The SQL uses something the agent is not allowed to use."""


@dataclass(frozen=True)
class Token:
    kind: str
    text: str

    @property
    def name(self) -> str:
        """The identifier this token stands for, in lower case."""
        text = self.text[1:-1] if self.kind == "quoted" else self.text
        return text.lower()


def tokenize(sql: str) -> list[Token]:
    return [Token(str(m.lastgroup), m.group()) for m in _TOKEN.finditer(sql)]


def _code(sql: str) -> list[Token]:
    return [token for token in tokenize(sql) if token.kind != "space"]


def strip_database(sql: str, database: str, table: str) -> str:
    """Turn `database.table` into `table`, so the sandbox database decides which copy is read."""
    tokens = tokenize(sql)
    solid = [i for i, token in enumerate(tokens) if token.kind != "space"]
    drop: set[int] = set()
    for a, b, c in zip(solid, solid[1:], solid[2:], strict=False):
        names = tokens[a].kind in ("word", "quoted") and tokens[c].kind in ("word", "quoted")
        if (
            names
            and tokens[b].text == "."
            and tokens[a].name == database.lower()
            and tokens[c].name == table.lower()
        ):
            drop.update((a, b))
    return "".join(token.text for i, token in enumerate(tokens) if i not in drop)


def strip_format(sql: str) -> str:
    """Drop a closing FORMAT clause. Client libraries add their own, and logged queries keep it."""
    tokens = tokenize(sql)
    solid = [i for i, token in enumerate(tokens) if token.kind != "space" and token.text != ";"]
    for position in range(1, len(solid) - 1):
        first, second = solid[position], solid[position + 1]
        rest = solid[position + 2 :]
        if (
            tokens[first].kind == "word"
            and tokens[first].name == "format"
            and tokens[second].kind == "word"
            # FORMAT can also be a column name, as in ORDER BY format DESC.
            and tokens[second].name not in ("asc", "desc")
            and (not rest or tokens[rest[0]].name == "settings")
        ):
            return "".join(t.text for i, t in enumerate(tokens) if i not in (first, second))
    return sql


def has_top_level_order_by(sql: str) -> bool:
    """Whether the row order of the final result is part of the query's meaning."""
    depth = 0
    tokens = _code(sql)
    for token, following in zip(tokens, tokens[1:], strict=False):
        if token.text == "(":
            depth += 1
        elif token.text == ")":
            depth -= 1
        elif depth == 0 and token.kind == "word" and token.name == "order":
            if following.name == "by":
                return True
    return False


class SqlPolicy:
    def __init__(self, table_functions: Iterable[str], databases: Iterable[str]):
        self._functions = {name.lower() for name in table_functions} - _HARMLESS_TABLE_FUNCTIONS
        self._databases = {name.lower() for name in databases}

    @classmethod
    def from_database(cls, db: Database) -> SqlPolicy:
        functions = db.query("SELECT name FROM system.table_functions").rows
        databases = db.query("SELECT name FROM system.databases").rows
        return cls((row[0] for row in functions), (row[0] for row in databases))

    def _check(self, sql: str) -> list[Token]:
        tokens = _code(sql)
        if not tokens:
            raise UnsafeSql("the SQL is empty")
        depth = 0
        for i, token in enumerate(tokens):
            following = tokens[i + 1].text if i + 1 < len(tokens) else ""
            if token.kind == "other":
                if token.text in "'\"`$#;":
                    raise UnsafeSql(f"character {token.text!r} is not allowed here")
                depth += (token.text == "(") - (token.text == ")")
                if depth < 0:
                    raise UnsafeSql("unbalanced parentheses")
            elif token.kind in ("word", "quoted"):
                if following == "(" and token.name in self._functions:
                    raise UnsafeSql(f"function {token.name} is not allowed")
                if following == "." and token.name in self._databases:
                    raise UnsafeSql(f"use the table name without a database, not {token.name}.")
                if token.kind == "word" and token.name in ("settings", "outfile"):
                    raise UnsafeSql(f"{token.name.upper()} is not allowed")
                if token.kind == "word" and token.name == "format" and following != "(":
                    raise UnsafeSql("FORMAT is not allowed")
        if depth:
            raise UnsafeSql("unbalanced parentheses")
        return tokens

    def check_select(self, sql: str) -> str:
        sql = sql.strip().rstrip(";").strip()
        if self._check(sql)[0].name not in ("select", "with"):
            raise UnsafeSql("only SELECT queries are allowed")
        return sql

    def check_projection(self, sql: str) -> str:
        sql = self.check_select(sql)
        if any(token.kind == "word" and token.name == "from" for token in _code(sql)):
            raise UnsafeSql("a projection has no FROM clause")
        return sql

    def check_expression(self, sql: str) -> str:
        sql = sql.strip()
        if any(token.kind == "word" and token.name == "select" for token in self._check(sql)):
            raise UnsafeSql("SELECT is not allowed in a key or index expression")
        return sql

    @staticmethod
    def check_index_type(index_type: str) -> str:
        index_type = index_type.strip()
        if not _INDEX_TYPE.match(index_type):
            raise UnsafeSql(f"unsupported skip index type: {index_type!r}")
        return index_type
