"""What the command line does with your data and your results."""

import json
from types import SimpleNamespace

import pytest

from querytuner import cli, workload
from querytuner.agent import TuneResult
from querytuner.db import DatabaseError


def test_demo_never_replaces_your_own_table(db, monkeypatch):
    monkeypatch.setattr(workload, "DEMO_DATABASE", "yours")
    db.command("CREATE DATABASE yours")
    db.command("CREATE TABLE yours.events (id UInt64) ENGINE = MergeTree ORDER BY id")
    db.command("INSERT INTO yours.events VALUES (1)")
    try:
        with pytest.raises(DatabaseError, match="left alone"):
            workload.create_demo(db, 5)
        assert db.query("SELECT count() FROM events", "yours").rows[0][0] == 1
    finally:
        db.command("DROP DATABASE yours SYNC")


def test_an_interrupted_run_keeps_its_results(tmp_path, monkeypatch):
    sandbox = SimpleNamespace(setup=lambda: None, cleanup=lambda: None, sampled=False)
    monkeypatch.setattr(cli, "Sandbox", lambda *_: sandbox)
    monkeypatch.setattr(cli, "Gate", lambda *_: SimpleNamespace())
    monkeypatch.setattr(cli.SqlPolicy, "from_database", lambda _: None)
    monkeypatch.setattr(cli.workload, "create_demo", lambda *_: None)
    monkeypatch.setattr(cli.Tracer, "from_env", lambda: cli.Tracer())

    def run(*arguments):
        arguments[-1](TuneResult(query="tenant_week", model="heuristic"))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.bench, "run", run)
    args = cli._parser().parse_args(["bench", "--models", "heuristic", "--out", str(tmp_path)])
    with pytest.raises(KeyboardInterrupt):
        cli._tuning(None, args)
    saved = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert [row["query"] for row in saved] == ["tenant_week"]
