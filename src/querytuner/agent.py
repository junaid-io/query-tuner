"""Tune one query, with a language model or with the rule-based baseline."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from anthropic import beta_tool

from . import heuristic
from .chats import ModelError, ToolResult, open_chat
from .db import DatabaseError
from .gate import QUERY_LIMITS, Gate, Verdict
from .models import DEFAULT_MODEL, HEURISTIC, LIBRARY, cost
from .sandbox import BASE, CANDIDATE, Candidate
from .sqlsafety import strip_database
from .tracing import Tracer

MAX_PREVIEW_ROWS = 50

SYSTEM = """\
You tune ClickHouse queries. You are given one slow query and the table it reads. Find the change \
that makes it fastest without changing its results.

You can propose any combination of:
- a new sorting key for the table
- a projection, either re-sorted (SELECT * ORDER BY ...) or pre-aggregated (SELECT ... GROUP BY ...)
- a data skipping index
- a rewrite of the query

test_candidate builds your proposal on a copy of the table, times it against an identical copy \
with the original schema, and applies these rules. A candidate is accepted only if:
- its results are identical to the original query's. Approximate functions such as uniq fail this
- a rewrite is also correct on a different set of rows, so do not hard-code values you have seen
- it is at least {min_speedup}x faster
- the table does not grow beyond {max_storage}x its size
- no other query in the workload gets worse. None may read more than {max_extra_rows}x the rows it \
reads now, or become clearly slower. The sorting key is shared by all of them

Accepted candidates are ranked by log2(speedup) - (storage_ratio - 1), so a small, targeted \
projection beats a full copy of the table with the same speed.

Start from the query plan and the column statistics. Use what each test tells you to choose the \
next one. You have {attempts} tests; stop early once you do not expect a better score. Then reply \
with two or three sentences on what limited the query and why the best change fixed it."""


@dataclass
class TuneResult:
    query: str
    model: str
    best: Verdict | None = None
    attempts: list[Verdict] = field(default_factory=list)
    failed_attempts: int = 0
    turns: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    cost_usd: float | None = 0.0
    seconds: float = 0.0
    finished: str = ""
    summary: str = ""
    error: str | None = None

    @property
    def speedup(self) -> float:
        """1.0 when nothing was accepted, because the query would be left as it is."""
        return self.best.speedup if self.best else 1.0

    def record(self, verdict: Verdict) -> None:
        self.attempts.append(verdict)
        if verdict.accepted and (self.best is None or verdict.score > self.best.score):
            self.best = verdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "model": self.model,
            "accepted": self.best is not None,
            "speedup": round(self.speedup, 2),
            "best": (
                {**self.best.to_dict(), "candidate": self.best.candidate.to_dict()}
                if self.best
                else None
            ),
            "attempts": [
                {**verdict.to_dict(), "candidate": verdict.candidate.to_dict()}
                for verdict in self.attempts
            ],
            "failed_attempts": self.failed_attempts,
            "turns": self.turns,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd if self.cost_usd is None else round(self.cost_usd, 5),
            "seconds": round(self.seconds, 1),
            "finished": self.finished,
            "summary": self.summary,
            "error": self.error,
        }


class _Tools:
    """The agent's tools for one query. They share the attempt budget and the result."""

    def __init__(self, gate: Gate, name: str, result: TuneResult, max_attempts: int):
        self.gate = gate
        self.name = name
        self.result = result
        self.remaining = max_attempts
        # Where the last tested candidate lives. The sandbox can still hold an earlier query's.
        self.last_tested: str | None = None

    def _select(self, sql: str) -> str:
        sandbox = self.gate.sandbox
        return self.gate.policy.check_select(strip_database(sql, sandbox.database, sandbox.table))

    def functions(self) -> list[Any]:
        gate = self.gate

        @beta_tool
        def describe_table() -> str:
            """Get the table's columns, types, sizes, distinct counts, sorting key and row count."""
            return json.dumps(gate.sandbox.describe())

        @beta_tool
        def explain_query(sql: str, on_last_candidate: bool = False) -> str:
            """Show the plan for a SELECT, with how many parts and granules each index selects.

            Args:
                sql: One SELECT query. Use the table name without a database.
                on_last_candidate: Explain against the last tested candidate's schema, to see
                    whether its key, projection or index was used.
            """
            if on_last_candidate and self.last_tested is None:
                raise ValueError("no candidate has been built yet, or the last one failed")
            database = self.last_tested if on_last_candidate and self.last_tested else BASE
            plan = gate.db.query(
                f"EXPLAIN indexes = 1, projections = 1 {self._select(sql)}", database, QUERY_LIMITS
            )
            return "\n".join(str(row[0]) for row in plan.rows)

        @beta_tool
        def run_query(sql: str) -> str:
            """Run a SELECT on the original table to learn about the data. Returns up to 50 rows.

            Args:
                sql: One SELECT query. Use the table name without a database.
            """
            found = gate.db.query(self._select(sql), BASE, QUERY_LIMITS)
            return json.dumps(
                {
                    "columns": found.columns,
                    "rows": found.rows[:MAX_PREVIEW_ROWS],
                    "truncated": len(found.rows) > MAX_PREVIEW_ROWS,
                    "rows_read": found.rows_read,
                },
                default=str,
            )

        @beta_tool
        def test_candidate(
            rationale: str,
            order_by: str | None = None,
            projection: str | None = None,
            index_expression: str | None = None,
            index_type: str | None = None,
            rewritten_sql: str | None = None,
        ) -> str:
            """Build a proposed change, measure it and get the verdict. Set at least one change.

            Args:
                rationale: One sentence on why this should help.
                order_by: New sorting key, as comma-separated expressions, for example
                    "tenant_id, ts". It replaces the current key.
                projection: Projection body without FROM, for example
                    "SELECT * ORDER BY user_id" or "SELECT country, count() GROUP BY country".
                index_expression: Column or expression for a skip index. Needs index_type.
                index_type: minmax, set(N), bloom_filter, bloom_filter(0.01),
                    tokenbf_v1(...) or ngrambf_v1(...).
                rewritten_sql: A replacement for the query that returns the same columns and rows.
            """
            if self.remaining <= 0:
                raise ValueError("no tests left; finish with your summary")
            candidate = Candidate(
                rationale, order_by, projection, index_expression, index_type, rewritten_sql
            )
            self.remaining -= 1
            self.last_tested = None
            verdict = gate.evaluate(self.name, candidate)
            self.last_tested = CANDIDATE if candidate.changes_schema else BASE
            self.result.record(verdict)
            return json.dumps(
                {**verdict.to_dict(), "score": verdict.score, "tests_left": self.remaining}
            )

        return [describe_table, explain_query, run_query, test_candidate]


def _run_agent(
    gate: Gate,
    name: str,
    result: TuneResult,
    tracer: Tracer,
    client: Any,
    effort: str,
    max_attempts: int,
    max_turns: int,
) -> None:
    functions = {tool.name: tool for tool in _Tools(gate, name, result, max_attempts).functions()}
    model = LIBRARY.find(result.model)
    system = SYSTEM.format(
        min_speedup=gate.limits.min_speedup,
        max_storage=gate.limits.max_storage_ratio,
        max_extra_rows=gate.limits.max_extra_rows,
        attempts=max_attempts,
    )
    chat = open_chat(model, system, [tool.to_dict() for tool in functions.values()], effort, client)
    prompt: Any = f"Table: {gate.sandbox.table}\n\nQuery:\n{gate.workload[name]}"
    chat.ask(prompt)
    for _ in range(max_turns):
        with tracer.step(
            model.name,
            "generation",
            model=model.name,
            input=prompt,
            model_parameters={"effort": effort},
        ) as generation:
            try:
                reply = chat.send()
            except ModelError as error:
                # Keep what the earlier turns found and what they cost.
                result.error = f"the model's API failed: {error}"
                generation.update(level="ERROR", status_message=str(error))
                return
            usage = reply.usage
            price = cost(model.price, usage, model.name)
            generation.update(
                output=reply.output,
                usage_details={
                    "input": usage["input"],
                    "output": usage["output"],
                    "cache_read_input_tokens": usage["cache_read"],
                    "cache_creation_input_tokens": usage["cache_write"],
                },
                cost_details=None if price is None else {"total": price},
                metadata={"stop_reason": reply.stop},
            )
        result.turns += 1
        for key, value in usage.items():
            result.tokens[key] = result.tokens.get(key, 0) + value
        if result.cost_usd is not None:
            result.cost_usd = None if price is None else result.cost_usd + price

        if reply.stop == "end":
            result.summary = reply.text
            return
        if reply.stop != "tools":
            # A cut-off or refused reply can contain tool calls that must not run.
            result.error = f"the model stopped early: {reply.stop}"
            return

        outputs = []
        for call in reply.calls:
            with tracer.step(call.name or "unknown tool", "tool", input=call.arguments) as span:
                try:
                    if call.problem:
                        raise ValueError(call.problem)
                    if call.name not in functions:
                        raise ValueError(f"unknown tool {call.name}")
                    output = ToolResult(call, functions[call.name].call(call.arguments))
                    span.update(output=output.content)
                except (ValueError, DatabaseError) as error:
                    # Bad input and rejected SQL are for the model to correct.
                    output = ToolResult(call, f"Error: {error}", is_error=True)
                    result.failed_attempts += call.name == "test_candidate"
                    span.update(output=output.content, level="WARNING")
            outputs.append(output)
        chat.answer(outputs)
        prompt = [{"tool": out.call.name, "result": out.content} for out in outputs]
    result.error = f"no final answer after {max_turns} turns"


def _run_heuristic(gate: Gate, name: str, result: TuneResult, tracer: Tracer) -> None:
    description = gate.sandbox.describe()
    columns = [column["name"] for column in description["columns"]]
    for candidate in heuristic.candidates(gate.workload[name], columns, description["sorting_key"]):
        with tracer.step("test_candidate", "tool", input=candidate.to_dict()) as span:
            try:
                verdict = gate.evaluate(name, candidate)
            except (ValueError, DatabaseError) as error:
                result.failed_attempts += 1
                span.update(output=f"Error: {error}", level="WARNING")
                continue
            result.record(verdict)
            span.update(output=verdict.to_dict())
    result.summary = result.best.candidate.rationale if result.best else "No rule helped."


def tune(
    gate: Gate,
    name: str,
    model: str = DEFAULT_MODEL,
    tracer: Tracer | None = None,
    client: Any = None,
    effort: str = "medium",
    max_attempts: int = 6,
    max_turns: int = 20,
    score_trace: bool = True,
) -> TuneResult:
    """Tune one query from the gate's workload and return the best accepted change."""
    tracer = tracer or Tracer()
    result = TuneResult(query=name, model=model)
    start = time.perf_counter()
    with tracer.trace(f"tune {name}", tags=[model], input=gate.workload[name]) as root:
        gate.check_query(name)
        if model == HEURISTIC:
            _run_heuristic(gate, name, result, tracer)
        else:
            _run_agent(gate, name, result, tracer, client, effort, max_attempts, max_turns)
        result.seconds = time.perf_counter() - start
        result.finished = datetime.now(UTC).isoformat("T", "seconds")
        root.update(output=result.to_dict())
        if score_trace:
            root.score_trace(name="speedup", value=result.speedup)
            root.score_trace(name="accepted", value=float(result.best is not None))
    return result
