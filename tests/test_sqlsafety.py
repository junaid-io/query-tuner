import pytest

from querytuner.sqlsafety import (
    SqlPolicy,
    UnsafeSql,
    has_top_level_order_by,
    strip_database,
    strip_format,
)

POLICY = SqlPolicy(["url", "file", "s3", "remote", "numbers"], ["system", "demo", "other"])


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT url, count() FROM events GROUP BY url",
        "WITH 5 AS n SELECT n FROM events;",
        "SELECT ';' FROM events -- a comment; with a semicolon",
        "SELECT e.url FROM events AS e WHERE url IN ('a', 'it''s', 'b\\'c')",
        "SELECT format('{}', url) FROM events",
    ],
)
def test_allows_ordinary_selects(sql):
    POLICY.check_select(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE events",
        "SELECT 1; DROP TABLE events",
        "SELECT * FROM url('http://example.com', CSV)",
        "SELECT * FROM `url` ('http://example.com', CSV)",
        "SELECT * FROM S3 /* gap */ ('http://example.com')",
        "SELECT * FROM system.users",
        "SELECT * FROM events, other . secrets",
        "SELECT 1 INTO OUTFILE 'x'",
        "SELECT 1 SETTINGS readonly = 0",
        "SELECT 1 FORMAT CSV",
        "SELECT 'unterminated",
        "SELECT $$text$$",
        "SELECT (1",
    ],
)
def test_rejects_everything_else(sql):
    with pytest.raises(UnsafeSql):
        POLICY.check_select(sql)


@pytest.mark.parametrize("sql", ["ts) SETTINGS x = 1 --(", "ts; DROP TABLE t", "(SELECT 1)", "a))"])
def test_key_expression_cannot_escape_its_parentheses(sql):
    with pytest.raises(UnsafeSql):
        POLICY.check_expression(sql)


def test_index_types():
    for good in ["minmax", "set(100)", "bloom_filter", "bloom_filter(0.01)"]:
        assert POLICY.check_index_type(good) == good
    for bad in ["minmax GRANULARITY 1, x", "set(1) )", "hypothesis"]:
        with pytest.raises(UnsafeSql):
            POLICY.check_index_type(bad)


def test_projection_has_no_from():
    POLICY.check_projection("SELECT * ORDER BY ts")
    with pytest.raises(UnsafeSql):
        POLICY.check_projection("SELECT * FROM events ORDER BY ts")


def test_strip_database_leaves_strings_and_other_names_alone():
    sql = "SELECT 'demo.events', events.ts FROM demo.events JOIN `demo`.`events` AS b"
    assert strip_database(sql, "demo", "events") == (
        "SELECT 'demo.events', events.ts FROM events JOIN `events` AS b"
    )


def test_order_by_counts_only_at_the_top_level():
    assert has_top_level_order_by("SELECT a FROM t ORDER BY a")
    assert not has_top_level_order_by("SELECT count() FROM (SELECT a FROM t ORDER BY a)")


def test_strip_format():
    assert strip_format("SELECT 1 FORMAT Native").strip() == "SELECT 1"
    assert strip_format("SELECT 1\nFORMAT JSON;").split() == ["SELECT", "1", ";"]
    assert strip_format("SELECT 1 FORMAT JSON SETTINGS a = 1").split()[-4:] == [
        "SETTINGS",
        "a",
        "=",
        "1",
    ]
    for unchanged in [
        "SELECT format FROM t",
        "SELECT a FROM t ORDER BY format DESC",
        "SELECT format('{}', a) FROM t",
        "SELECT ' FORMAT JSON'",
    ]:
        assert strip_format(unchanged) == unchanged
