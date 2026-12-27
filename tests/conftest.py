"""Shared fixtures. Tests run on embedded ClickHouse, or on CLICKHOUSE_HOST if it is set."""

import pytest

from querytuner.db import connect
from querytuner.gate import Gate, Limits
from querytuner.sandbox import Sandbox
from querytuner.sqlsafety import SqlPolicy
from querytuner.workload import DEMO_WORKLOAD, create_demo

ROWS = 1_000_000


@pytest.fixture(scope="session")
def db(tmp_path_factory):
    database = connect(str(tmp_path_factory.mktemp("clickhouse")))
    create_demo(database, ROWS)
    yield database
    database.close()


@pytest.fixture(scope="session")
def gate(db):
    sandbox = Sandbox(db, "demo", "events")
    sandbox.setup()
    # Whether a change reads less data is deterministic; how much faster it is
    # on a busy machine is not. The speed rules have their own tests.
    limits = Limits(runs=3, min_speedup=0.0, beat_fastest=False)
    yield Gate(db, sandbox, DEMO_WORKLOAD, SqlPolicy.from_database(db), limits)
    sandbox.cleanup()
