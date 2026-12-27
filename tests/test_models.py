"""Models from other providers, against a local server that is as strict as the real ones."""

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from querytuner import chats, models
from querytuner.agent import tune
from querytuner.models import HANDOVER, Library, check_url

GOOD = {"rationale": "Sort by the filter", "projection": "SELECT * ORDER BY user_id"}
KEY = "sk-test-key"


class Provider(BaseHTTPRequestHandler):
    """Answers with a test, then a summary. Refuses requests that the real APIs refuse."""

    requests: list = []
    busy = 0

    def log_message(self, *_): ...

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _allowed(self):
        if self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self._send(401, {"error": {"message": f"wrong key: {self.headers.get('Authorization')}"}})
        return False

    def do_GET(self):
        if self._allowed():
            self._send(200, {"data": [{"id": "models/good-model"}, {"id": "other"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self._allowed():
            return
        if type(self).busy:
            type(self).busy -= 1
            self._send(429, {"error": {"message": "slow down"}})
            return
        self.requests.append(body)
        if self.path.endswith("/responses"):
            self._send(*self.openai_reply(body))
        else:
            self._send(*self.chat_reply(body))

    def openai_reply(self, body):
        assert body["store"] is False and body["tools"][0]["parameters"]["type"] == "object"
        usage = {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 200},
            "output_tokens": 100,
        }
        call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "test_candidate",
            "arguments": json.dumps(GOOD),
        }
        thought = {"type": "reasoning", "id": "rs_1", "encrypted_content": "abc", "summary": []}
        if len(body["input"]) == 1:
            return 200, {"status": "completed", "output": [thought, call], "usage": usage}
        if body["input"][1:3] != [thought, call] or body["input"][3]["call_id"] != "call_1":
            return 400, {"error": {"message": "the reasoning was not sent back"}}
        text = {"type": "output_text", "text": "Done."}
        message = {"type": "message", "role": "assistant", "content": [text]}
        return 200, {"status": "completed", "output": [message], "usage": usage}

    def chat_reply(self, body):
        # Gemini leaves thinking out of completion_tokens.
        usage = {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1100}
        signature = {"google": {"thought_signature": "abc"}}
        if len(body["messages"]) == 2:
            call = {
                "id": "",
                "type": "function",
                "function": {"name": "test_candidate", "arguments": json.dumps(GOOD)},
                "extra_content": signature,
            }
            message = {"role": "assistant", "content": None, "refusal": None, "tool_calls": [call]}
            reason = "tool_calls"
        else:
            sent, answer = body["messages"][2:4]
            if None in sent.values() or sent["tool_calls"][0].get("extra_content") != signature:
                return 400, [{"error": {"message": "missing a thought_signature"}}]
            if not answer["tool_call_id"] or answer["tool_call_id"] != sent["tool_calls"][0]["id"]:
                return 400, [{"error": {"message": "the result matches no call"}}]
            message, reason = {"role": "assistant", "content": "Done."}, "stop"
        return 200, {"choices": [{"message": message, "finish_reason": reason}], "usage": usage}


@pytest.fixture
def server(monkeypatch):
    Provider.requests, Provider.busy = [], 0
    http = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setattr(chats.time, "sleep", lambda _: None)
    yield f"http://127.0.0.1:{http.server_port}/v1"
    http.shutdown()
    http.server_close()


@pytest.fixture
def library(monkeypatch):
    found = Library()
    for module in (chats, models):
        monkeypatch.setattr(module, "LIBRARY", found)
    monkeypatch.setattr("querytuner.agent.LIBRARY", found)
    return found


def point_at(monkeypatch, provider, url):
    changed = dataclasses.replace(models.PROVIDERS[provider], base_url=url)
    monkeypatch.setitem(models.PROVIDERS, provider, changed)


@pytest.mark.parametrize(
    ("provider", "model", "price"),
    [
        # 500 new, 200 written and 300 read from the cache, 100 out.
        ("openai", "gpt-6.2-sol", 2 * (500 * 2 + 200 * 2.5 + 300 * 0.1 + 100 * 10) / 1e6),
        ("google", "gemini-4-carbon", 2 * (1000 * 4 + 100 * 20) / 1e6),
    ],
)
def test_full_run(gate, server, library, monkeypatch, provider, model, price):
    point_at(monkeypatch, provider, server)
    library.set_key(provider, KEY)
    Provider.busy = 2
    result = tune(gate, "user_timeline", model)
    assert result.error is None
    assert result.best.candidate.projection == GOOD["projection"]
    assert result.summary == "Done."
    assert result.cost_usd == pytest.approx(price)
    assert len(Provider.requests) == 2


def test_added_endpoint(gate, server, library):
    model = library.add("custom", "good-model", server, KEY)
    chats.check(model)
    result = tune(gate, "user_timeline", model.id)
    assert result.best is not None
    # Without prices the cost is unknown, not zero.
    assert result.cost_usd is None
    assert "reasoning_effort" not in Provider.requests[0]


def test_problems_are_found_before_a_run(server, library, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    point_at(monkeypatch, "openai", server)
    with pytest.raises(ValueError, match="no API key for OpenAI"):
        chats.check(library.find("gpt-6.2-sol"))
    library.set_key("openai", KEY)
    with pytest.raises(ValueError, match="no model called gpt-6.2-sol"):
        chats.check(library.find("gpt-6.2-sol"))
    library.set_key("openai", "sk-wrong-key")
    with pytest.raises(chats.ModelError) as caught:
        chats.check(library.find("gpt-6.2-sol"))
    assert "401" in str(caught.value) and "sk-wrong-key" not in str(caught.value)


def test_invalid_arguments_are_returned_to_the_model():
    assert chats._call("1", "run_query", "{not json").problem
    assert chats._call("1", "run_query", "[1]").problem
    assert chats._call("1", "describe_table", "").arguments == {}


def test_find(monkeypatch):
    library = Library()
    assert library.find("claude-opus-5-6").provider == "anthropic"
    assert library.find("gpt-9").provider == "openai"
    assert library.find("openrouter/meta/some-model").name == "meta/some-model"
    assert library.find("ollama/qwen3").price == (0, 0, 0)
    with pytest.raises(ValueError, match="unknown model"):
        library.find("mystery")
    monkeypatch.setenv("QUERYTUNER_BASE_URL", "https://models.example/v1/")
    assert library.find("custom/mine").url == "https://models.example/v1"


@pytest.mark.parametrize(
    "url",
    [
        "http://models.example/v1",
        "ftp://x",
        "example.com",
        "https://user:pw@example.com",
        "file:///",
    ],
)
def test_unsafe_addresses(url):
    with pytest.raises(ValueError):
        check_url(url)


def test_handover_carries_everything_and_is_removed(monkeypatch):
    before, after = Library(), Library()
    before.set_key("google", "gm-secret")
    added = before.add("custom", "mine", "http://localhost:8000/v1", "own-key", (1.0, 2.0, 1.0))
    monkeypatch.setenv(HANDOVER, before.dump())
    after.load_handover()
    assert after.find(added.id) == added
    assert after.key(after.find("gemini-4-neon")) == "gm-secret"
    assert HANDOVER not in models.os.environ
