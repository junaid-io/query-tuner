"""Sandbox copies of the table being tuned. The source table is only ever read."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .db import Database, DatabaseError, identifier, literal
from .sqlsafety import SqlPolicy, strip_database

BASE = "querytuner_base"
CANDIDATE = "querytuner_candidate"
HOLDOUT = "querytuner_holdout"
_MARKER = "Created by querytuner. Safe to drop."
# Other engines give the sorting key a meaning beyond speed (ReplacingMergeTree
# deduplicates on it, for example), so changing it would change results.
_ENGINES = {"MergeTree", "ReplicatedMergeTree", "SharedMergeTree"}


@dataclass(frozen=True)
class Candidate:
    """One proposed change. Any combination of the parts may be set."""

    rationale: str = ""
    order_by: str | None = None
    projection: str | None = None
    index_expression: str | None = None
    index_type: str | None = None
    rewritten_sql: str | None = None

    @property
    def changes_schema(self) -> bool:
        return bool(self.order_by or self.projection or self.index_expression)

    @property
    def kind(self) -> str:
        parts = {
            "sorting key": self.order_by,
            "projection": self.projection,
            "skip index": self.index_expression,
            "rewrite": self.rewritten_sql,
        }
        return " + ".join(name for name, value in parts.items() if value) or "none"

    def checked(self, policy: SqlPolicy, database: str, table: str) -> Candidate:
        """Return a copy whose SQL has passed the safety checks, or raise UnsafeSql."""
        if self.kind == "none":
            raise ValueError("the candidate changes nothing")
        if bool(self.index_expression) != bool(self.index_type):
            raise ValueError("index_expression and index_type must be set together")
        rewrite = self.rewritten_sql
        return Candidate(
            rationale=self.rationale,
            order_by=policy.check_expression(self.order_by) if self.order_by else None,
            projection=policy.check_projection(self.projection) if self.projection else None,
            index_expression=(
                policy.check_expression(self.index_expression) if self.index_expression else None
            ),
            index_type=policy.check_index_type(self.index_type) if self.index_type else None,
            rewritten_sql=(
                policy.check_select(strip_database(rewrite, database, table)) if rewrite else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value}

    def migration(self, database: str, table: str) -> str:
        """SQL a person can review and run on the real table. Never run by this package."""
        name = f"{identifier(database)}.{identifier(table)}"
        steps = []
        if self.order_by:
            new = f"{identifier(database)}.{identifier(table + '_new')}"
            steps.append(
                "-- A sorting key can't be changed in place: build a new table, then swap.\n"
                "-- Stop writes first, and keep PARTITION BY, TTL and SETTINGS from the original.\n"
                f"CREATE TABLE {new} AS {name} ENGINE = MergeTree ORDER BY ({self.order_by});\n"
                f"INSERT INTO {new} SELECT * FROM {name};\n"
                f"EXCHANGE TABLES {new} AND {name};"
            )
        if self.projection:
            steps.append(
                f"ALTER TABLE {name} ADD PROJECTION tuned ({self.projection});\n"
                f"ALTER TABLE {name} MATERIALIZE PROJECTION tuned;"
            )
        if self.index_expression:
            steps.append(
                f"ALTER TABLE {name} ADD INDEX tuned_index ({self.index_expression}) "
                f"TYPE {self.index_type} GRANULARITY 1;\n"
                f"ALTER TABLE {name} MATERIALIZE INDEX tuned_index;"
            )
        if self.rewritten_sql:
            steps.append(f"-- Replace the query with:\n{self.rewritten_sql};")
        return "\n\n".join(steps)


class Sandbox:
    """Three databases that each hold a table with the source table's name.

    base:      a fresh copy with the original schema
    candidate: the same rows with the proposed schema
    holdout:   about half of the rows, used to check that a rewrite generalises

    The baseline is a copy too, built the same way as the candidate. Timing a
    candidate against the live table would credit it for having fewer parts.
    """

    def __init__(self, db: Database, database: str, table: str, max_rows: int = 20_000_000):
        self.db = db
        self.database = database
        self.table = table
        self.max_rows = max_rows
        self.sampled = False
        self._description: dict[str, Any] | None = None

        rows = db.query(
            "SELECT engine, sorting_key, partition_key, total_rows FROM system.tables "
            f"WHERE database = {literal(database)} AND name = {literal(table)}"
        ).rows
        if not rows:
            raise DatabaseError(f"table {database}.{table} does not exist")
        engine, self.sorting_key, self.partition_key, total = rows[0]
        self.source_rows = int(total or 0)
        if engine not in _ENGINES:
            raise DatabaseError(f"{engine} tables are not supported, only plain MergeTree")

    def _name(self, database: str) -> str:
        return f"{identifier(database)}.{identifier(self.table)}"

    def _reset(self, database: str) -> None:
        found = self.db.query(
            f"SELECT comment FROM system.databases WHERE name = {literal(database)}"
        ).rows
        if found and found[0][0] != _MARKER:
            raise DatabaseError(f"database {database} exists but was not created by querytuner")
        self.db.command(f"DROP DATABASE IF EXISTS {identifier(database)} SYNC")
        self.db.command(f"CREATE DATABASE {identifier(database)} COMMENT {literal(_MARKER)}")

    def _create(self, database: str, like: str, order_by: str) -> None:
        partition = f"PARTITION BY {self.partition_key} " if self.partition_key else ""
        self.db.command(
            f"CREATE TABLE {self._name(database)} AS {like} ENGINE = MergeTree "
            f"{partition}ORDER BY ({order_by})"
        )

    def _fill(self, database: str, source: str, where: str = "") -> None:
        target = self._name(database)
        self.db.command(f"INSERT INTO {target} SELECT * FROM {source} {where}")
        self.db.command(f"OPTIMIZE TABLE {target} FINAL")

    def setup(self) -> None:
        source = self._name(self.database)
        where = ""
        if self.source_rows > self.max_rows:
            self.sampled = True
            where = f"WHERE rand64() % {self.source_rows} < {self.max_rows}"
        for database in (BASE, HOLDOUT):
            self._reset(database)
            self._create(database, source, self.sorting_key)
        self._fill(BASE, source, where)
        self._fill(HOLDOUT, self._name(BASE), "WHERE cityHash64(*) % 2 = 0")

    def build(self, candidate: Candidate) -> None:
        self._reset(CANDIDATE)
        self._create(CANDIDATE, self._name(BASE), candidate.order_by or self.sorting_key)
        name = self._name(CANDIDATE)
        # Added before the insert, so they are built along with the data.
        if candidate.projection:
            self.db.command(f"ALTER TABLE {name} ADD PROJECTION tuned ({candidate.projection})")
        if candidate.index_expression:
            self.db.command(
                f"ALTER TABLE {name} ADD INDEX tuned_index ({candidate.index_expression}) "
                f"TYPE {candidate.index_type} GRANULARITY 1"
            )
        self._fill(CANDIDATE, self._name(BASE))

    def size(self, database: str) -> int:
        rows = self.db.query(
            "SELECT sum(bytes_on_disk) FROM system.parts WHERE active "
            f"AND database = {literal(database)} AND table = {literal(self.table)}"
        ).rows
        return int(rows[0][0] or 0)

    def describe(self) -> dict[str, Any]:
        """What the agent sees about the table."""
        if self._description is None:
            columns = self.db.query(
                "SELECT name, type, data_compressed_bytes FROM system.columns "
                f"WHERE database = {literal(BASE)} AND table = {literal(self.table)} "
                "ORDER BY position"
            ).rows
            distinct = self.db.query(
                "SELECT count(), "
                + ", ".join(f"uniqCombined({identifier(name)})" for name, _, _ in columns)
                + f" FROM {identifier(self.table)}",
                BASE,
            ).rows[0]
            self._description = {
                "table": self.table,
                "rows": int(distinct[0]),
                "sorting_key": self.sorting_key,
                "partition_key": self.partition_key or None,
                "bytes_on_disk": self.size(BASE),
                "columns": [
                    {
                        "name": name,
                        "type": kind,
                        "compressed_bytes": int(size),
                        "approx_distinct": int(count),
                    }
                    for (name, kind, size), count in zip(columns, distinct[1:], strict=True)
                ],
            }
        return self._description

    def cleanup(self) -> None:
        for database in (BASE, CANDIDATE, HOLDOUT):
            self._reset(database)
            self.db.command(f"DROP DATABASE {identifier(database)} SYNC")
