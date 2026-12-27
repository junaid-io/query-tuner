"""The dashboard: what it reads, what it refuses, and starting and stopping a run."""

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from querytuner.dashboard import Dashboard, Runner, page, saved_runs
from querytuner.models import HANDOVER, Library

ROW = {
    "query": "tenant_week",
    "model": "heuristic",
    "accepted": True,
    "speedup": 4.0,
    "attempts": [],
    "failed_attempts": 0,
    "cost_usd": 0.0,
    "seconds": 2.0,
}


class FakeRunner(Runner):
    """Runs a short script in place of a benchmark."""

    script = "print('started', flush=True); import time; time.sleep(60)"

    def _command(self, *extra):
        return [sys.executable, "-c", self.script, *extra]


@pytest.fixture
def dashboard(tmp_path):
    library = Library()
    runner = FakeRunner([], tmp_path, library)
    queries = ["tenant_week", "url_latency"]
    yield Dashboard("demo.events", queries, tmp_path, runner, library, "medium", 6)
    runner.stop(wait=True)


@pytest.fixture
def address(dashboard):
    server = dashboard.server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def request(url, body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers)) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def wait_for(condition):
    end = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


def test_saved_runs_skips_other_files(tmp_path):
    (tmp_path / "older").mkdir()
    (tmp_path / "older" / "benchmark.json").write_text(json.dumps([ROW, {**ROW, "speedup": 1.0}]))
    (tmp_path / "half.json").write_text('[{"query": ')
    (tmp_path / "other.json").write_text('{"name": "something else"}')
    (tmp_path / "zero.json").write_text(json.dumps([{**ROW, "speedup": 0}]))
    (run,) = saved_runs(tmp_path)
    assert run["id"] == "older/benchmark.json"
    assert run["summary"][0]["speedup"] == pytest.approx(2.0)
    assert saved_runs(tmp_path / "missing") == []


def test_text_from_a_model_cannot_end_the_script():
    html = page({"title": "</script><script>alert(1)</script>", "runs": []})
    assert "alert(1)" in html
    assert "<script>alert(1)" not in html


def test_requests_from_elsewhere_are_refused(dashboard, address):
    start = {"queries": ["tenant_week"], "models": ["heuristic"], "effort": "low", "attempts": 1}
    assert request(address + "/")[0] == 200
    assert request(address + "/api/state", Host="evil.example")[0] == 403
    assert request(address + "/api/start", start)[0] == 403
    assert not dashboard.runner.state()["running"]


@pytest.mark.parametrize(
    "change",
    [
        {"queries": ["--out=/tmp"]},
        {"queries": []},
        {"models": ["some-model"]},
        {"effort": "extreme"},
        {"attempts": 1000},
        {"attempts": "6"},
    ],
)
def test_bad_choices_are_refused(dashboard, change):
    good = {"queries": ["tenant_week"], "models": ["heuristic"], "effort": "low", "attempts": 1}
    with pytest.raises(ValueError):
        dashboard.start({**good, **change})
    assert not dashboard.runner.state()["running"]


def test_start_and_stop(dashboard, address):
    token = {"X-Querytuner-Token": dashboard.token}
    start = {"queries": ["tenant_week"], "models": ["heuristic"], "effort": "low", "attempts": 1}
    status, body = request(address + "/api/start", start, **token)
    assert status == 200 and json.loads(body)["job"]["running"]
    wait_for(lambda: dashboard.runner.state()["log"] == ["started"])

    status, body = request(address + "/api/start", start, **token)
    assert status == 400 and "already" in body

    assert request(address + "/api/stop", {}, **token)[0] == 200
    wait_for(lambda: not dashboard.runner.state()["running"])
    assert dashboard.runner.state()["stopping"]


def test_keys_never_reach_the_page_or_the_log(dashboard, address, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gm-from-terminal")
    token = {"X-Querytuner-Token": dashboard.token}
    start = {"queries": ["tenant_week"], "models": ["gpt-6.2-sol"], "effort": "low", "attempts": 1}
    status, body = request(address + "/api/start", start, **token)
    assert status == 400 and "OpenAI" in body

    key = {"provider": "openai", "key": "sk-typed-in"}
    status, body = request(address + "/api/key", key, **token)
    sources = {provider["id"]: provider["key"] for provider in json.loads(body)["providers"]}
    assert (sources["openai"], sources["google"], sources["anthropic"]) == (
        "added",
        "terminal",
        None,
    )
    model = {"provider": "custom", "name": "mine", "url": "http://localhost:9/v1", "key": "own-key"}
    status, body = request(address + "/api/model", model, **token)
    assert json.loads(body)["added"] == "custom/mine"

    # The run gets the keys, and if it prints them they are taken out.
    dashboard.runner.script = f"import os; print(os.environ[{HANDOVER!r}])"
    assert request(address + "/api/start", start, **token)[0] == 200
    wait_for(lambda: dashboard.runner.state()["log"])
    assert dashboard.runner.state()["log"][0].count("[key]") == 2

    shown = page(dashboard.data(live=True)) + json.dumps(dashboard.state())
    for secret in ("sk-typed-in", "own-key", "gm-from-terminal"):
        assert secret not in shown
    assert "live" not in dashboard.data(live=False)


def test_demo_site(tmp_path):
    path = Path(__file__).parents[1] / "scripts" / "build_demo.py"
    subprocess.run([sys.executable, str(path), str(tmp_path)], check=True)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<title>querytuner demo</title>" in html
    data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["demo"].startswith("https://github.com/")
    assert "live" not in data and data["runs"][0]["finished"].startswith("2026-")
