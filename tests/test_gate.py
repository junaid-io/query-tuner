import dataclasses

import pytest

from querytuner.db import DatabaseError, Result
from querytuner.gate import Gate, Limits, Measurement, Verdict, same_result
from querytuner.heuristic import candidates, filter_columns
from querytuner.sandbox import BASE, HOLDOUT, Candidate, Sandbox


def result(rows, columns=("a",)):
    return Result(list(columns), rows, 0.0, 0, 0)


def test_same_result():
    assert same_result(result([[1], [2]]), result([[2], [1]]), ordered=False)
    assert not same_result(result([[1], [2]]), result([[2], [1]]), ordered=True)
    assert same_result(result([[0.1 + 0.2]]), result([[0.3]]), ordered=True)
    assert not same_result(result([[100]]), result([[101]]), ordered=True)
    assert not same_result(result([[1]]), result([[1]], ["b"]), ordered=True)


def test_sandbox_copies(gate, db):
    count = "SELECT count(), sum(cityHash64(*)) FROM events"
    assert db.query(count, BASE).rows == db.query(count, "demo").rows
    share = db.query("SELECT count() FROM events", HOLDOUT).rows[0][0]
    assert 490_000 < share < 510_000


def test_projection_is_accepted_and_reads_less(gate):
    verdict = gate.evaluate("user_timeline", Candidate(projection="SELECT * ORDER BY user_id"))
    assert verdict.accepted, verdict.reasons
    assert verdict.after.rows_read < verdict.before.rows_read / 10
    assert verdict.storage_ratio > 1.5


def test_new_sorting_key_that_hurts_another_query_is_rejected(gate, monkeypatch):
    # Rows read alone are enough, so this does not depend on how busy the machine is.
    monkeypatch.setattr(gate, "limits", dataclasses.replace(gate.limits, regression_time=1e9))
    verdict = gate.evaluate("user_timeline", Candidate(order_by="user_id, ts"))
    assert not verdict.accepted
    assert verdict.reasons == ["other queries in the workload got worse"]
    assert any(line.startswith("event_range") for line in verdict.regressions)


def test_when_another_query_counts_as_worse(gate, monkeypatch):
    fast, slow = Measurement(0.01, 0.01, 100, 100), Measurement(0.05, 0.05, 100, 100)
    wide = dataclasses.replace(slow, rows_read=150)
    # Four times the rows is worse even when the clock does not show it.
    hidden = dataclasses.replace(fast, rows_read=400)
    monkeypatch.setattr(gate, "compare", lambda *_: (fast, slow, None, None))
    assert gate._regressions("user_timeline") == []
    for worse in (wide, hidden):
        monkeypatch.setattr(gate, "compare", lambda *_, after=worse: (fast, after, None, None))
        assert len(gate._regressions("user_timeline")) == len(gate.workload) - 1


def test_correct_rewrite_is_accepted(gate):
    rewrite = gate.workload["monthly_country"].replace(
        "toYYYYMM(ts) = 202602", "ts >= '2026-02-01 00:00:00' AND ts < '2026-03-01 00:00:00'"
    )
    verdict = gate.evaluate("monthly_country", Candidate(rewritten_sql=rewrite))
    assert not [reason for reason in verdict.reasons if "result" in reason]


def test_approximate_rewrite_is_rejected(gate):
    rewrite = "SELECT uniqHLL12(tenant_id, user_id) AS users FROM events WHERE ts >= '2026-03-01'"
    verdict = gate.evaluate("distinct_users", Candidate(rewritten_sql=rewrite))
    assert "the results differ from the original query" in verdict.reasons


def test_hard_coded_answer_is_rejected(gate, db):
    row = db.query(gate.workload["url_latency"], BASE).rows[0]
    rewrite = f"SELECT {row[0]} AS hits, {row[1]!r} AS avg_ms, {row[2]} AS max_ms"
    verdict = gate.evaluate("url_latency", Candidate(rewritten_sql=rewrite))
    assert verdict.reasons == ["the rewrite gives a wrong result on a different set of rows"]


def test_a_speedup_within_the_noise_is_rejected(gate, monkeypatch):
    monkeypatch.setattr(gate, "limits", Limits())
    rewrite = Candidate(rewritten_sql=gate.workload["event_range"])
    same = gate._run(gate.workload["event_range"], BASE)
    before = Measurement(seconds=0.020, fastest=0.010, rows_read=100, bytes_read=100)
    for seconds, reasons in [(0.012, ["the speedup is within timing noise"]), (0.009, [])]:
        after = dataclasses.replace(before, seconds=seconds, fastest=seconds)
        monkeypatch.setattr(gate, "compare", lambda *_, a=after: (before, a, same, same))
        assert gate.evaluate("event_range", rewrite).reasons == reasons


def test_storage_and_speed_limits(gate, monkeypatch):
    strict = dataclasses.replace(gate.limits, max_storage_ratio=1.1, min_speedup=1e6)
    monkeypatch.setattr(gate, "limits", strict)
    verdict = gate.evaluate("user_timeline", Candidate(projection="SELECT * ORDER BY user_id"))
    assert not verdict.accepted
    assert any("below the required" in reason for reason in verdict.reasons)
    assert any("storage grows" in reason for reason in verdict.reasons)


def test_score_charges_for_storage():
    before, after = Measurement(0.04, 0.04, 1, 1), Measurement(0.01, 0.01, 1, 1)
    small = Verdict(Candidate(), True, [], before, after, storage_ratio=1.1)
    large = Verdict(Candidate(), True, [], before, after, storage_ratio=2.0)
    assert small.score > large.score == pytest.approx(1.0)


def test_unstable_query_is_refused(gate, db):
    unstable = Gate(db, gate.sandbox, {"q": "SELECT rand() FROM events LIMIT 3"}, gate.policy)
    with pytest.raises(DatabaseError, match="different results"):
        unstable.check_query("q")


def test_empty_candidate_and_bad_sql_are_errors(gate):
    with pytest.raises(ValueError, match="changes nothing"):
        gate.evaluate("user_timeline", Candidate(rationale="hope"))
    with pytest.raises(DatabaseError):
        gate.evaluate("user_timeline", Candidate(order_by="no_such_column"))


def test_queries_cannot_write(gate, db):
    with pytest.raises(DatabaseError):
        gate._run("CREATE TABLE x (a Int8) ENGINE = Memory", BASE)


def test_sandbox_refuses_unsuitable_tables(db):
    with pytest.raises(DatabaseError, match="does not exist"):
        Sandbox(db, "demo", "missing")
    db.command(
        "CREATE TABLE IF NOT EXISTS demo.dedup (a Int8) ENGINE = ReplacingMergeTree ORDER BY a"
    )
    with pytest.raises(DatabaseError, match="not supported"):
        Sandbox(db, "demo", "dedup")


def test_sandbox_never_drops_a_database_it_did_not_create(db):
    sandbox = Sandbox(db, "demo", "events")
    db.command("CREATE DATABASE precious")
    try:
        with pytest.raises(DatabaseError, match="not created by querytuner"):
            sandbox._reset("precious")
    finally:
        db.command("DROP DATABASE precious")


def test_large_tables_are_sampled(db):
    sandbox = Sandbox(db, "demo", "events", max_rows=100_000)
    counts = []
    sandbox._reset = lambda _: None
    sandbox._create = lambda *_: None
    sandbox._fill = lambda _, source, where="": counts.append(
        db.query(f"SELECT count() FROM demo.events {where}").rows[0][0]
    )
    sandbox.setup()
    assert sandbox.sampled and 95_000 < counts[0] < 105_000


def test_heuristic_reads_the_where_clause():
    sql = "SELECT a FROM t WHERE b = 1 AND c >= 2 AND c < 9 AND d IN (1, 2)"
    assert filter_columns(sql, ["a", "b", "c", "d"]) == (["b", "d"], ["c"])
    assert [c.kind for c in candidates(sql, ["a", "b", "c", "d"], "a")] == [
        "skip index",
        "projection",
        "sorting key",
    ]
    assert candidates("SELECT count() FROM t", ["a"], "a") == []


def test_default_limits_are_strict():
    assert Limits().min_speedup > 1


# Fixes written by hand for the four demo queries that the rules cannot improve.
HAND_WRITTEN = {
    "hourly_traffic": Candidate(
        projection="SELECT toStartOfHour(ts), event_type, count() "
        "GROUP BY toStartOfHour(ts), event_type",
    ),
    "monthly_country": Candidate(
        projection="SELECT toDate(ts), country, count(), avg(duration_ms) "
        "GROUP BY toDate(ts), country",
        rewritten_sql="SELECT country, count() AS events, avg(duration_ms) AS avg_ms FROM events "
        "WHERE toDate(ts) >= '2026-02-01' AND toDate(ts) < '2026-03-01' "
        "GROUP BY country ORDER BY country",
    ),
    "distinct_users": Candidate(
        projection="SELECT tenant_id, user_id, max(ts) GROUP BY tenant_id, user_id",
        rewritten_sql="SELECT count() AS users FROM (SELECT tenant_id, user_id FROM events "
        "GROUP BY tenant_id, user_id HAVING max(ts) >= '2026-03-01 00:00:00')",
    ),
    "buyers_activity": Candidate(
        projection="SELECT tenant_id, user_id, event_type ORDER BY tenant_id, user_id",
        rewritten_sql="SELECT count() AS events FROM events WHERE tenant_id = 3 AND user_id IN "
        "(SELECT user_id FROM events WHERE tenant_id = 3 AND event_type = 'purchase')",
    ),
}


@pytest.mark.parametrize("name", HAND_WRITTEN)
def test_every_query_can_be_improved(gate, name):
    verdict = gate.evaluate(name, HAND_WRITTEN[name])
    assert verdict.accepted, verdict.reasons
    assert verdict.after.rows_read < verdict.before.rows_read / 2
