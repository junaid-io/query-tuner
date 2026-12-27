"""Compare models over a whole workload and write the results table."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from statistics import geometric_mean
from typing import Any

from .agent import TuneResult, tune
from .chats import ModelError
from .db import DatabaseError
from .gate import Gate
from .tracing import Tracer


def _safe_tune(gate: Gate, name: str, model: str, **options: Any) -> TuneResult:
    """Record a failure as a result, so one bad query does not lose the rest of the run."""
    try:
        return tune(gate, name, model, **options)
    except (ModelError, DatabaseError) as error:
        return TuneResult(query=name, model=model, error=str(error), cost_usd=None)


def run(
    gate: Gate,
    queries: list[str],
    models: list[str],
    tracer: Tracer,
    client: Any,
    effort: str,
    max_attempts: int,
    report: Callable[[TuneResult], None],
) -> list[TuneResult]:
    results: list[TuneResult] = []
    options = {
        "tracer": tracer,
        "client": client,
        "effort": effort,
        "max_attempts": max_attempts,
    }

    def one(name: str, model: str, **extra: Any) -> TuneResult:
        result = _safe_tune(gate, name, model, **options, **extra)
        results.append(result)
        report(result)
        return result

    if not tracer.enabled:
        for model in models:
            for name in queries:
                one(name, model)
        return results

    from langfuse import Evaluation

    dataset_name = f"querytuner {gate.sandbox.database}.{gate.sandbox.table}"
    tracer.client.create_dataset(name=dataset_name)
    for name in queries:
        # A fixed id updates the item on later runs instead of adding a copy.
        tracer.client.create_dataset_item(
            dataset_name=dataset_name,
            id=f"{dataset_name} {name}",
            input={"query": name, "sql": gate.workload[name]},
        )
    items = [
        item
        for item in tracer.client.get_dataset(dataset_name).items
        if item.input["query"] in queries
    ]

    def score(*, output: dict[str, Any], **_: Any) -> list[Evaluation]:
        scores = [
            Evaluation(name="speedup", value=output["speedup"]),
            Evaluation(name="accepted", value=float(output["accepted"])),
        ]
        if output["cost_usd"] is not None:
            scores.append(Evaluation(name="cost_usd", value=output["cost_usd"]))
        return scores

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for model in models:

        def task(*, item: Any, model: str = model, **_: Any) -> dict[str, Any]:
            return one(item.input["query"], model, score_trace=False).to_dict()

        tracer.client.run_experiment(
            name=dataset_name,
            run_name=f"{model} {stamp}",
            data=items,
            task=task,
            evaluators=[score],
            # Queries running side by side would distort each other's timings.
            max_concurrency=1,
            metadata={"model": model, "effort": effort},
        )
    return results


def _money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.3f}"


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Totals for each model, from saved result rows."""
    totals = []
    for model in dict.fromkeys(row["model"] for row in rows):
        own = [row for row in rows if row["model"] == model]
        costs = [row.get("cost_usd") for row in own]
        totals.append(
            {
                "model": model,
                "queries": len(own),
                "improved": sum(bool(row.get("accepted")) for row in own),
                "errors": sum(bool(row.get("error")) for row in own),
                "speedup": geometric_mean([row["speedup"] for row in own]),
                "tests": sum(
                    len(row.get("attempts", [])) + row.get("failed_attempts", 0) for row in own
                ),
                "cost_usd": None if None in costs else sum(c for c in costs if c is not None),
                "seconds": sum(row.get("seconds", 0) for row in own),
            }
        )
    return totals


def markdown(results: list[TuneResult]) -> str:
    models = list(dict.fromkeys(result.model for result in results))
    queries = list(dict.fromkeys(result.query for result in results))
    lines = [
        "| Model | Queries improved | Mean speedup | Tests run | Cost | Time |",
        "|---|---|---|---|---|---|",
    ]
    for total in summarize([result.to_dict() for result in results]):
        lines.append(
            f"| {total['model']} | {total['improved']}/{total['queries']} "
            f"| {total['speedup']:.1f}x | {total['tests']} "
            f"| {_money(total['cost_usd'])} | {total['seconds']:.0f}s |"
        )
    lines += [
        "",
        "Mean speedup is the geometric mean, counting a query with no accepted change as 1x.",
        "",
        "| Query | " + " | ".join(models) + " |",
        "|---" * (len(models) + 1) + "|",
    ]
    found = {(result.query, result.model): result for result in results}
    for query in queries:
        cells = []
        for model in models:
            result = found.get((query, model))
            if result is None:
                cells.append("not run")
            elif result.best:
                cells.append(f"{result.speedup:.1f}x ({result.best.candidate.kind})")
            else:
                cells.append("error" if result.error else "no change")
        lines.append(f"| {query} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
