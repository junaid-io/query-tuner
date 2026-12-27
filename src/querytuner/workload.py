"""Demo data and queries, and loading a workload from files or from query_log."""

from __future__ import annotations

from pathlib import Path

from .db import Database, DatabaseError, literal

DEMO_DATABASE = "demo"
DEMO_TABLE = "events"

_CREATE = """
CREATE TABLE demo.events
(
    event_id    UInt64,
    ts          DateTime('UTC'),
    tenant_id   UInt32,
    user_id     UInt64,
    session_id  String,
    event_type  LowCardinality(String),
    url         String,
    country     LowCardinality(String),
    duration_ms UInt32,
    revenue     Decimal(12, 2)
)
ENGINE = MergeTree
ORDER BY event_id
"""

_COLUMNS = [
    "event_id",
    "ts",
    "tenant_id",
    "user_id",
    "session_id",
    "event_type",
    "url",
    "country",
    "duration_ms",
    "revenue",
]

# Every value is a hash of the row number, so each run creates the same data.
# Tenants and pages are skewed: a few are large and most are small.
_INSERT = """
INSERT INTO demo.events
SELECT
    cityHash64(number, 'event') AS event_id,
    toDateTime('2026-01-01 00:00:00', 'UTC') + cityHash64(number, 'ts') % (90 * 86400) AS ts,
    toUInt32(500 * pow((cityHash64(number, 'tenant') % 100000) / 100000, 3)) AS tenant_id,
    tenant_id * 1000 + cityHash64(number, 'user') % 1000 AS user_id,
    lower(hex(cityHash64(user_id, toStartOfHour(ts)))) AS session_id,
    ['view', 'view', 'view', 'view', 'view', 'view', 'click', 'click', 'signup', 'purchase']
        [cityHash64(number, 'type') % 10 + 1] AS event_type,
    concat('/products/', toString(toUInt32(
        20000 * pow((cityHash64(number, 'url') % 100000) / 100000, 2)))) AS url,
    ['US', 'US', 'US', 'GB', 'DE', 'FR', 'IN', 'BR', 'JP', 'AU']
        [cityHash64(number, 'country') % 10 + 1] AS country,
    toUInt32(20 + cityHash64(number, 'duration') % 3000) AS duration_ms,
    if(event_type = 'purchase', (cityHash64(number, 'revenue') % 50000) / 100, 0) AS revenue
FROM numbers({rows})
"""

DEMO_WORKLOAD = {
    "tenant_week": """
        SELECT toDate(ts) AS day, count() AS events, uniqExact(user_id) AS users
        FROM demo.events
        WHERE tenant_id = 42 AND ts >= '2026-02-01 00:00:00' AND ts < '2026-02-08 00:00:00'
        GROUP BY day ORDER BY day""",
    "user_timeline": """
        SELECT ts, event_type, url, event_id
        FROM demo.events
        WHERE user_id = 42007
        ORDER BY ts DESC, event_id LIMIT 50""",
    "daily_revenue": """
        SELECT toDate(ts) AS day, sum(revenue) AS revenue, count() AS orders
        FROM demo.events
        WHERE event_type = 'purchase'
        GROUP BY day ORDER BY day""",
    "monthly_country": """
        SELECT country, count() AS events, avg(duration_ms) AS avg_ms
        FROM demo.events
        WHERE toYYYYMM(ts) = 202602
        GROUP BY country ORDER BY country""",
    "tenant_top_urls": """
        SELECT url, count() AS views
        FROM demo.events
        WHERE tenant_id = 7 AND event_type = 'view'
        GROUP BY url ORDER BY views DESC, url LIMIT 20""",
    "session_replay": """
        SELECT ts, event_type, url, event_id
        FROM demo.events
        WHERE session_id = (
            SELECT min(session_id) FROM demo.events WHERE event_id < 100000000000000)
        ORDER BY ts, event_id""",
    "url_latency": """
        SELECT count() AS hits, avg(duration_ms) AS avg_ms, max(duration_ms) AS max_ms
        FROM demo.events
        WHERE url = '/products/12345'""",
    "buyers_activity": """
        SELECT count() AS events
        FROM demo.events
        WHERE tenant_id = 3 AND user_id IN (
            SELECT user_id FROM demo.events WHERE event_type = 'purchase')""",
    "distinct_users": """
        SELECT count() AS users
        FROM (SELECT DISTINCT tenant_id, user_id FROM demo.events
              WHERE toDate(ts) >= '2026-03-01')""",
    "hourly_traffic": """
        SELECT toStartOfHour(ts) AS hour, event_type, count() AS events
        FROM demo.events
        GROUP BY hour, event_type ORDER BY hour, event_type""",
    # Already fast. It is here to catch changes that speed up one query by
    # giving up the sorting key another one depends on.
    "event_range": """
        SELECT count() AS events, sum(duration_ms) AS total_ms
        FROM demo.events
        WHERE event_id < 100000000000000""",
}
DEMO_GUARDS = {"event_range"}


def create_demo(db: Database, rows: int) -> None:
    """Create demo.events, replacing it only if the row count is different.

    A table of that name with other columns is someone's own data, so it is left alone.
    """
    columns = db.query(
        "SELECT name FROM system.columns "
        f"WHERE database = {literal(DEMO_DATABASE)} AND table = {literal(DEMO_TABLE)} "
        "ORDER BY position"
    ).rows
    if columns and [row[0] for row in columns] != _COLUMNS:
        raise DatabaseError(
            f"{DEMO_DATABASE}.{DEMO_TABLE} exists but is not the demo table, so it was left alone. "
            "Pass --workload to tune your own table"
        )
    found = db.query(
        "SELECT total_rows FROM system.tables "
        f"WHERE database = {literal(DEMO_DATABASE)} AND name = {literal(DEMO_TABLE)}"
    ).rows
    if found and int(found[0][0] or 0) == rows:
        return
    db.command("CREATE DATABASE IF NOT EXISTS demo")
    db.command("DROP TABLE IF EXISTS demo.events SYNC")
    db.command(_CREATE)
    db.command(_INSERT.format(rows=int(rows)))


def load_workload(directory: str) -> dict[str, str]:
    """Read one query from each .sql file. The file name is the query name."""
    queries = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(Path(directory).glob("*.sql"))
    }
    if not queries:
        raise FileNotFoundError(f"no .sql files in {directory}")
    return queries


def slowest_queries(db: Database, database: str, table: str, limit: int, days: int) -> list[str]:
    """The SELECTs that cost the most total time on one table, from system.query_log."""
    # On a service with several replicas this reads the log of only the one that answers.
    return [
        row[0]
        for row in db.query(
            "SELECT any(query) FROM system.query_log "
            "WHERE type = 'QueryFinish' AND query_kind = 'Select' AND is_initial_query "
            f"AND event_time > now() - INTERVAL {int(days)} DAY "
            f"AND tables = [{literal(f'{database}.{table}')}] "
            "GROUP BY normalized_query_hash ORDER BY sum(query_duration_ms) DESC "
            f"LIMIT {int(limit)}"
        ).rows
    ]
