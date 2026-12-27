"""The checks that decide whether a candidate is accepted.

The agent proposes; this module decides. Nothing here calls a model.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from .db import Database, DatabaseError, Result
from .sandbox import BASE, CANDIDATE, HOLDOUT, Candidate, Sandbox
from .sqlsafety import SqlPolicy, has_top_level_order_by, strip_database, strip_format

# readonly = 2 allows SELECT only. A fixed thread count makes timings steadier and easier to
# compare between machines.
QUERY_LIMITS = {"max_execution_time": 60, "max_threads": 4, "readonly": 2}


@dataclass(frozen=True)
class Limits:
    runs: int = 5
    regression_runs: int = 3
    min_speedup: float = 1.2
    # The usual time of a change has to beat the best time of the original.
    beat_fastest: bool = True
    max_storage_ratio: float = 2.5
    # Another query counts as worse if it reads far more rows, whatever the clock says. Rows read
    # do not change between runs or machines; the time of a query that takes 2 ms does.
    max_extra_rows: float = 2.0
    # Below that, it has to be slower AND read more rows.
    regression_time: float = 1.5
    regression_rows: float = 1.2


@dataclass(frozen=True)
class Measurement:
    seconds: float
    fastest: float
    rows_read: int
    bytes_read: int


@dataclass
class Verdict:
    candidate: Candidate
    accepted: bool
    reasons: list[str]
    before: Measurement
    after: Measurement
    storage_ratio: float = 1.0
    regressions: list[str] = field(default_factory=list)

    @property
    def speedup(self) -> float:
        return self.before.seconds / max(self.after.seconds, 1e-6)

    @property
    def score(self) -> float:
        """Ranks accepted candidates: one extra copy of the table must buy a doubling in speed."""
        return math.log2(max(self.speedup, 1e-6)) - (self.storage_ratio - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reasons": self.reasons,
            "change": self.candidate.kind,
            "speedup": round(self.speedup, 2),
            "milliseconds": {
                "before": round(self.before.seconds * 1000, 2),
                "after": round(self.after.seconds * 1000, 2),
            },
            "rows_read": {"before": self.before.rows_read, "after": self.after.rows_read},
            "bytes_read": {"before": self.before.bytes_read, "after": self.after.bytes_read},
            "storage_ratio": round(self.storage_ratio, 3),
            "regressions": self.regressions,
        }


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            # Sums of floats depend on the order in which rows are read.
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (a != a and b != b)
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def same_result(a: Result, b: Result, ordered: bool) -> bool:
    if a.columns != b.columns or len(a.rows) != len(b.rows):
        return False
    left, right = a.rows, b.rows
    if not ordered:
        left, right = sorted(left, key=repr), sorted(right, key=repr)
    return _same_value(left, right)


class Gate:
    def __init__(
        self,
        db: Database,
        sandbox: Sandbox,
        workload: Mapping[str, str],
        policy: SqlPolicy,
        limits: Limits | None = None,
    ):
        self.db = db
        self.sandbox = sandbox
        self.policy = policy
        self.limits = limits or Limits()
        # Called with the query name after each candidate, to show progress.
        self.on_verdict: Callable[[str, Verdict], None] | None = None
        self.workload = {
            name: strip_format(strip_database(sql, sandbox.database, sandbox.table))
            .strip()
            .rstrip(";")
            for name, sql in workload.items()
        }

    def _run(self, sql: str, database: str) -> Result:
        return self.db.query(sql, database, QUERY_LIMITS)

    def compare(
        self, before: tuple[str, str], after: tuple[str, str], runs: int
    ) -> tuple[Measurement, Measurement, Result, Result]:
        """Time two (sql, database) pairs in alternation, so drift affects both equally."""
        results = [self._run(*before), self._run(*after)]  # Warm up; not timed.
        times: list[list[float]] = [[], []]
        for _ in range(runs):
            for side, target in enumerate((before, after)):
                times[side].append(self._run(*target).elapsed)
        first, second = (
            Measurement(
                median(times[i]), min(times[i]), results[i].rows_read, results[i].bytes_read
            )
            for i in (0, 1)
        )
        return first, second, results[0], results[1]

    def check_query(self, name: str) -> None:
        """Raise if the query can't be compared because its result changes between runs."""
        sql = self.workload[name]
        ordered = has_top_level_order_by(sql)
        if not same_result(self._run(sql, BASE), self._run(sql, BASE), ordered):
            raise DatabaseError(f"query {name} returns different results each time")

    def evaluate(self, name: str, candidate: Candidate) -> Verdict:
        """Build and measure a candidate. Raises DatabaseError if ClickHouse rejects it."""
        candidate = candidate.checked(self.policy, self.sandbox.database, self.sandbox.table)
        original = self.workload[name]
        ordered = has_top_level_order_by(original)
        proposed = candidate.rewritten_sql or original
        database = BASE
        storage_ratio = 1.0
        if candidate.changes_schema:
            self.sandbox.build(candidate)
            database = CANDIDATE
            storage_ratio = self.sandbox.size(CANDIDATE) / max(self.sandbox.size(BASE), 1)

        before, after, expected, actual = self.compare(
            (original, BASE), (proposed, database), self.limits.runs
        )
        verdict = Verdict(candidate, False, [], before, after, storage_ratio)
        reasons = verdict.reasons

        if not same_result(expected, actual, ordered):
            reasons.append("the results differ from the original query")
        elif candidate.rewritten_sql and not same_result(
            self._run(original, HOLDOUT), self._run(proposed, HOLDOUT), ordered
        ):
            reasons.append("the rewrite gives a wrong result on a different set of rows")

        if verdict.speedup < self.limits.min_speedup:
            reasons.append(
                f"speedup {verdict.speedup:.2f}x is below the required {self.limits.min_speedup}x"
            )
        elif self.limits.beat_fastest and after.seconds >= before.fastest:
            reasons.append("the speedup is within timing noise")
        if storage_ratio > self.limits.max_storage_ratio:
            reasons.append(
                f"storage grows {storage_ratio:.2f}x, "
                f"over the {self.limits.max_storage_ratio}x limit"
            )
        # The remaining check is the slowest, so skip it if the candidate already failed.
        if candidate.changes_schema and not reasons:
            verdict.regressions = self._regressions(name)
            if verdict.regressions:
                reasons.append("other queries in the workload got worse")
        verdict.accepted = not reasons
        if self.on_verdict:
            self.on_verdict(name, verdict)
        return verdict

    def _regressions(self, tuned: str) -> list[str]:
        worse = []
        for name, sql in self.workload.items():
            if name == tuned:
                continue
            before, after, _, _ = self.compare(
                (sql, BASE), (sql, CANDIDATE), self.limits.regression_runs
            )
            slower = after.seconds / max(before.seconds, 1e-6)
            more_rows = after.rows_read / max(before.rows_read, 1)
            clearly_slower = (
                slower > self.limits.regression_time and more_rows > self.limits.regression_rows
            )
            if more_rows > self.limits.max_extra_rows or clearly_slower:
                worse.append(
                    f"{name}: reads {more_rows:.1f}x the rows, takes {slower:.1f}x the time"
                )
        return worse
