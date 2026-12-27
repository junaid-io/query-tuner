"""The agent loop with a scripted Claude, and tracing against a local stand-in for Langfuse."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import httpx
import pytest
from anthropic import APIConnectionError
from anthropic.types.beta import BetaMessage
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from querytuner import bench
from querytuner.agent import tune
from querytuner.models import CATALOG, cost
from querytuner.sandbox import Candidate
from querytuner.tracing import Tracer

MODEL = "claude-opus-5-6"


def reply(stop_reason, *content):
    return BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "content": list(content),
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 100,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        }
    )


def call(name, number=1, **arguments):
    return {"type": "tool_use", "id": f"toolu_{number}", "name": name, "input": arguments}


def text(value):
    return {"type": "text", "text": value}


class ScriptedClaude:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def tool_results(self, request):
        return self.requests[request]["messages"][-1]["content"]


GOOD = {"rationale": "Sort by the filter", "projection": "SELECT * ORDER BY user_id"}


def test_full_run(gate):
    thinking = {"type": "thinking", "thinking": "", "signature": "abc"}
    claude = ScriptedClaude(
        reply(
            "tool_use",
            thinking,
            call("describe_table", 1),
            call("explain_query", 2, sql="SELECT count() FROM demo.events WHERE user_id = 1"),
            call("run_query", 3, sql="SELECT number FROM numbers(80)"),
        ),
        reply("tool_use", call("test_candidate", 4, **GOOD)),
        reply("tool_use", call("explain_query", 5, sql="SELECT 1", on_last_candidate=True)),
        reply("end_turn", text("The filter column was not in the key.")),
    )
    result = tune(gate, "user_timeline", MODEL, client=claude)

    assert result.error is None
    assert result.best.candidate.projection == GOOD["projection"]
    assert result.summary == "The filter column was not in the key."
    assert result.turns == 4
    assert result.cost_usd == pytest.approx(4 * (1000 * 4 + 100 * 20) / 1e6)

    # Every tool call is answered, together, in one message.
    first = claude.tool_results(1)
    assert [block["tool_use_id"] for block in first] == ["toolu_1", "toolu_2", "toolu_3"]
    assert not any(block.get("is_error") for block in first)
    assert "user_id" in first[0]["content"]
    assert "ReadFromMergeTree" in first[1]["content"]
    preview = json.loads(first[2]["content"])
    assert len(preview["rows"]) == 50 and preview["truncated"]
    # Thinking goes back unchanged, and earlier messages are never edited.
    assert claude.requests[1]["messages"][1]["content"][0].signature == "abc"
    assert claude.requests[3]["messages"][:3] == claude.requests[1]["messages"]


def test_mistakes_are_returned_to_the_model(gate):
    claude = ScriptedClaude(
        reply(
            "tool_use",
            call("run_query", 1, sql="DROP TABLE events"),
            call("run_query", 2, sql="SELECT nope FROM events"),
            call("run_query", 3, query="SELECT 1"),
            call("test_candidate", 4, rationale="x", order_by="a) ; DROP TABLE events"),
            call("made_up", 5),
        ),
        reply("end_turn", text("Nothing helped.")),
    )
    result = tune(gate, "user_timeline", MODEL, client=claude)
    assert all(block["is_error"] for block in claude.tool_results(1))
    assert result.best is None and result.speedup == 1.0
    assert result.failed_attempts == 1


def test_attempt_budget(gate):
    claude = ScriptedClaude(
        reply("tool_use", call("test_candidate", 1, **GOOD), call("test_candidate", 2, **GOOD)),
        reply("end_turn", text("Done.")),
    )
    result = tune(gate, "user_timeline", MODEL, client=claude, max_attempts=1)
    assert len(result.attempts) == 1
    assert "no tests left" in claude.tool_results(1)[1]["content"]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_cut_off_reply_runs_no_tools(gate, stop_reason):
    claude = ScriptedClaude(reply(stop_reason, call("test_candidate", 1, **GOOD)))
    result = tune(gate, "user_timeline", MODEL, client=claude)
    assert result.attempts == [] and stop_reason in result.error


def test_api_failure_keeps_earlier_work(gate):
    failure = APIConnectionError(request=httpx.Request("POST", "http://localhost"))
    claude = ScriptedClaude(reply("tool_use", call("test_candidate", 1, **GOOD)), failure)
    result = tune(gate, "user_timeline", MODEL, client=claude)
    assert "API failed" in result.error
    assert result.best is not None and result.cost_usd > 0


def test_explain_never_shows_an_earlier_candidate(gate):
    gate.evaluate("user_timeline", Candidate(projection=GOOD["projection"]))
    explain = {"sql": "SELECT * FROM events WHERE user_id = 1", "on_last_candidate": True}
    rewrite = gate.workload["tenant_week"]
    claude = ScriptedClaude(
        reply("tool_use", call("explain_query", 1, **explain)),
        reply("tool_use", call("test_candidate", 2, rationale="x", rewritten_sql=rewrite)),
        reply("tool_use", call("explain_query", 3, **explain)),
        reply("end_turn", text("Done.")),
    )
    tune(gate, "tenant_week", MODEL, client=claude)
    assert claude.tool_results(1)[0]["is_error"]
    # A rewrite alone is tested on the original schema.
    assert "tuned" not in claude.tool_results(3)[0]["content"]


def test_turn_limit(gate):
    claude = ScriptedClaude(*[reply("tool_use", call("describe_table")) for _ in range(2)])
    result = tune(gate, "user_timeline", MODEL, client=claude, max_turns=2)
    assert "after 2 turns" in result.error


def test_cost():
    usage = {"input": 0, "output": 0, "cache_read": 1_000_000, "cache_write": 1_000_000}
    assert cost(CATALOG[MODEL].price, usage) == pytest.approx(5.00 + 0.20)
    assert cost(None, usage) is None
    long_prompt = {"input": 200_000, "output": 0, "cache_read": 0, "cache_write": 0}
    haiku = "claude-haiku-5-5"
    assert cost(CATALOG[haiku].price, long_prompt, haiku) == pytest.approx(0.10)


class FakeLangfuse(BaseHTTPRequestHandler):
    """Just enough of the Langfuse API to store a dataset and accept scores."""

    items: dict = {}
    posts: list = []

    def log_message(self, *_):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _dataset(self, name):
        now = "2026-01-01T00:00:00Z"
        return {
            "id": "d",
            "name": name,
            "projectId": "p",
            "metadata": None,
            "createdAt": now,
            "updatedAt": now,
        }

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or "{}")
        path = urlparse(self.path).path
        self.posts.append((path, body))
        if path.endswith("/dataset-items"):
            now = "2026-01-01T00:00:00Z"
            self.items[body["id"]] = {
                "id": body["id"],
                "status": "ACTIVE",
                "input": body["input"],
                "expectedOutput": None,
                "metadata": None,
                "mediaReferences": [],
                "datasetId": "d",
                "datasetName": body["datasetName"],
                "createdAt": now,
                "updatedAt": now,
            }
            self._send(self.items[body["id"]])
        elif path.endswith("/datasets"):
            self._send(self._dataset(body["name"]))
        else:
            self._send({"successes": [], "errors": []})

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path.endswith("/dataset-items"):
            items = list(self.items.values())
            meta = {"page": 1, "limit": 50, "totalItems": len(items), "totalPages": 1}
            self._send({"data": items, "meta": meta})
        elif "/datasets/" in path:
            self._send(self._dataset(path.rsplit("/", 1)[1]))
        else:
            organization = {"id": "o", "name": "org"}
            project = {"id": "p", "name": "project", "organization": organization, "metadata": {}}
            self._send({"data": [project]})


@pytest.fixture
def langfuse():
    FakeLangfuse.items, FakeLangfuse.posts = {}, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLangfuse)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    spans = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        base_url=f"http://127.0.0.1:{server.server_port}",
        span_exporter=spans,
    )
    yield SimpleNamespace(client=client, spans=spans, posts=FakeLangfuse.posts)
    client.shutdown()
    server.shutdown()


def test_langfuse_trace_and_experiment(gate, langfuse):
    tracer = Tracer(langfuse.client)
    claude = ScriptedClaude(
        reply("tool_use", call("test_candidate", 1, **GOOD)),
        reply("end_turn", text("Done.")),
    )
    tune(gate, "user_timeline", MODEL, tracer, claude)
    tracer.flush()
    spans = {span.name: span for span in langfuse.spans.get_finished_spans()}
    kinds = {name: span.attributes["langfuse.observation.type"] for name, span in spans.items()}
    assert kinds == {
        "tune user_timeline": "agent",
        MODEL: "generation",
        "test_candidate": "tool",
    }
    root = spans["tune user_timeline"]
    assert spans[MODEL].parent.span_id == root.context.span_id
    assert spans["test_candidate"].parent.span_id == root.context.span_id
    assert '"input": 1000' in spans[MODEL].attributes["langfuse.observation.usage_details"]
    assert '"name": "speedup"' in json.dumps(langfuse.posts)

    seen = []
    results = bench.run(
        gate, ["user_timeline"], ["heuristic"], tracer, None, "medium", 6, seen.append
    )
    tracer.flush()
    assert len(results) == len(seen) == 1
    assert results[0].best is not None
    # The SDK links a run to its dataset through attributes on the spans.
    item = "querytuner demo.events user_timeline"
    linked = [
        span
        for span in langfuse.spans.get_finished_spans()
        if span.attributes.get("langfuse.experiment.item.id") == item
    ]
    assert "tune user_timeline" in {span.name for span in linked}
    assert {span.attributes["langfuse.experiment.dataset.id"] for span in linked} == {"d"}

    table = bench.markdown(results)
    assert "| heuristic | 1/1 |" in table
    assert "| user_timeline |" in table
