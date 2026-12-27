"""Command line: querytuner tune | bench | dashboard | capture."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import webbrowser
from collections.abc import Mapping
from pathlib import Path
from textwrap import dedent

from . import bench, dashboard, workload
from .agent import TuneResult, tune
from .chats import ModelError, check
from .db import Database, DatabaseError, connect
from .gate import Gate, Verdict
from .models import DEFAULT_MODEL, HEURISTIC, LIBRARY
from .sandbox import Sandbox
from .sqlsafety import SqlPolicy
from .tracing import Tracer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="querytuner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    table = argparse.ArgumentParser(add_help=False)
    table.add_argument("--database", default=workload.DEMO_DATABASE)
    table.add_argument("--table", default=workload.DEMO_TABLE)
    table.add_argument(
        "--data-dir", default=".querytuner", help="where embedded ClickHouse stores data"
    )

    tuning = argparse.ArgumentParser(add_help=False, parents=[table])
    tuning.add_argument("--workload", help="folder of .sql files; the default is the demo workload")
    tuning.add_argument("--rows", type=int, default=5_000_000, help="demo table size")
    tuning.add_argument("--max-rows", type=int, default=20_000_000, help="sample larger tables")
    tuning.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    tuning.add_argument("--max-attempts", type=int, default=6, help="candidates tested per query")
    tuning.add_argument("--out", default="results", help="folder for the results")

    one = commands.add_parser("tune", parents=[tuning], help="tune one query")
    one.add_argument("query", help="query name from the workload")
    one.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"a model name, provider/name, or '{HEURISTIC}'"
    )

    many = commands.add_parser("bench", parents=[tuning], help="compare models over the workload")
    many.add_argument("--models", nargs="+", default=[HEURISTIC, DEFAULT_MODEL])
    many.add_argument("--queries", nargs="+", help="only these queries")

    show = commands.add_parser(
        "dashboard", parents=[tuning], help="open a local page with results, and start runs from it"
    )
    show.add_argument("--port", type=int, default=8321)
    show.add_argument("--no-browser", action="store_true", help="only print the address")
    show.add_argument(
        "--export", metavar="FILE", help="write the results to one HTML file to share, then exit"
    )

    capture = commands.add_parser(
        "capture", parents=[table], help="save a table's costliest queries from system.query_log"
    )
    capture.add_argument("--limit", type=int, default=10)
    capture.add_argument("--days", type=int, default=7)
    capture.add_argument("--out", default="workload")
    return parser


def _capture(db: Database, args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = workload.slowest_queries(db, args.database, args.table, args.limit, args.days)
    for number, sql in enumerate(queries, start=1):
        (out / f"query_{number:02}.sql").write_text(sql + "\n", encoding="utf-8")
    print(f"Saved {len(queries)} queries to {out}")


def _progress(result: TuneResult) -> None:
    if result.best:
        outcome = f"{result.speedup:.1f}x faster with {result.best.candidate.kind}"
    else:
        outcome = result.error or "no accepted change"
    print(f"{result.model:<20} {result.query:<20} {outcome}  ({result.seconds:.0f}s)", flush=True)


def _attempt(query: str, verdict: Verdict) -> None:
    outcome = "accepted" if verdict.accepted else "rejected, " + "; ".join(verdict.reasons)
    print(f"  {query}: {verdict.candidate.kind} {verdict.speedup:.1f}x, {outcome}", flush=True)


def _save(
    out: Path,
    name: str,
    results: list[TuneResult],
    queries: Mapping[str, str],
    args: argparse.Namespace,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in results:
        row = {**result.to_dict(), "sql": dedent(queries[result.query]).strip()}
        if result.best:
            row["migration"] = result.best.candidate.migration(args.database, args.table)
        rows.append(row)
    body = json.dumps(rows, indent=2, default=str)
    (out / f"{name}.json").write_text(body + "\n", encoding="utf-8")
    parts = [f"# {name}\n", bench.markdown(results)]
    for result in results:
        if result.best:
            parts.append(
                f"## {result.query} ({result.model})\n\n{result.summary}\n\n"
                f"```sql\n{result.best.candidate.migration(args.database, args.table)}\n```\n"
            )
    (out / f"{name}.md").write_text("\n".join(parts), encoding="utf-8")


def _queries(args: argparse.Namespace) -> tuple[dict[str, str], set[str]]:
    """The workload, and the names of the queries that are only there to be protected."""
    if args.workload:
        return workload.load_workload(args.workload), set()
    if (args.database, args.table) == (workload.DEMO_DATABASE, workload.DEMO_TABLE):
        return workload.DEMO_WORKLOAD, workload.DEMO_GUARDS
    raise ValueError("--workload is required for your own table")


def _dashboard(args: argparse.Namespace) -> int:
    queries, guards = _queries(args)
    options = ["database", "table", "data_dir", "rows", "max_rows"]
    arguments = [f"--{name.replace('_', '-')}={getattr(args, name)}" for name in options]
    if args.workload:
        arguments.append(f"--workload={args.workload}")
    out = Path(args.out)
    runner = dashboard.Runner(arguments, out, LIBRARY)
    view = dashboard.Dashboard(
        f"{args.database}.{args.table}",
        [name for name in queries if name not in guards],
        out,
        runner,
        LIBRARY,
        args.effort,
        args.max_attempts,
    )
    if args.export:
        found = view.data(live=False)
        if not found["runs"]:
            raise FileNotFoundError(f"no results in {out}. Run 'querytuner bench' first")
        Path(args.export).write_text(dashboard.page(found), encoding="utf-8")
        print(f"Saved {args.export}")
        return 0

    server = view.server(args.port)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Dashboard: {address}\nPress Ctrl+C to close it.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Closed.")
    finally:
        server.server_close()
        runner.stop(wait=True)
    return 0


def _tuning(db: Database, args: argparse.Namespace) -> int:
    queries, guards = _queries(args)

    if args.command == "tune":
        models, names = [args.model], [args.query]
    else:
        models = args.models
        names = args.queries or [name for name in queries if name not in guards]
    unknown = set(names) - set(queries)
    if unknown:
        raise ValueError(f"unknown query {sorted(unknown)}; choose from {sorted(queries)}")

    # Before the slow part, and before anything is spent.
    for model in models:
        if model != HEURISTIC:
            check(LIBRARY.find(model))
    if not args.workload:
        workload.create_demo(db, args.rows)
    tracer = Tracer.from_env()
    sandbox = Sandbox(db, args.database, args.table, args.max_rows)
    print("Copying the table into the sandbox...", flush=True)
    sandbox.setup()
    if sandbox.sampled:
        print(f"Using a sample of about {args.max_rows:,} of {sandbox.source_rows:,} rows.")
    gate = Gate(db, sandbox, queries, SqlPolicy.from_database(db))
    gate.on_verdict = _attempt
    out = Path(args.out)
    name = args.query if args.command == "tune" else "benchmark"
    results: list[TuneResult] = []

    def report(result: TuneResult) -> None:
        # Results cost money, so save after every query in case the run is interrupted.
        results.append(result)
        _save(out, name, results, queries, args)
        _progress(result)

    try:
        if args.command == "tune":
            result = tune(
                gate, args.query, args.model, tracer, None, args.effort, args.max_attempts
            )
            report(result)
        else:
            bench.run(gate, names, models, tracer, None, args.effort, args.max_attempts, report)
    finally:
        tracer.flush()
        sandbox.cleanup()

    print()
    print(bench.markdown(results))
    print(f"Saved {out / name}.md and {out / name}.json")
    return 1 if any(result.error for result in results) else 0


def main() -> int:
    args = _parser().parse_args()
    # The dashboard stops a run with these. Some shells start programs with Ctrl+C ignored, and
    # Windows needs its own signal.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    db = None
    try:
        LIBRARY.load_handover()
        if args.command == "dashboard":
            return _dashboard(args)
        db = connect(args.data_dir)
        if args.command == "capture":
            _capture(db, args)
            return 0
        return _tuning(db, args)
    except (ModelError, DatabaseError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped. Finished queries are saved.", file=sys.stderr)
        return 130
    finally:
        if db is not None:
            db.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
