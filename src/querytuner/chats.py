"""One conversation with a model, in the format its provider uses.

The agent loop sees the same three steps for all of them: send, read the reply, add tool results.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx

from .models import LIBRARY, PROVIDERS, Model

MAX_TOKENS = 16_000
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
_RETRIES = 4


class ModelError(RuntimeError):
    """The model's API could not be reached or refused the request."""


@dataclass
class Call:
    id: str
    name: str
    arguments: Any
    # Set when the model wrote arguments that are not valid JSON.
    problem: str | None = None


@dataclass
class ToolResult:
    call: Call
    content: str
    is_error: bool = False


@dataclass
class Reply:
    text: str
    calls: list[Call]
    # "end", "tools", or why the reply was cut off.
    stop: str
    usage: dict[str, int]
    output: Any = field(default=None, repr=False)


def _call(identifier: str, name: str, arguments: str) -> Call:
    try:
        parsed = json.loads(arguments or "{}")
    except ValueError:
        return Call(identifier, name, {}, "the arguments are not valid JSON")
    if not isinstance(parsed, dict):
        return Call(identifier, name, {}, "the arguments must be a JSON object")
    return Call(identifier, name, parsed)


class MessagesChat:
    """Anthropic's Messages API."""

    def __init__(
        self, model: Model, system: str, tools: list[dict[str, Any]], effort: str, client: Any
    ):
        self._client: Any = client or anthropic.Anthropic(api_key=LIBRARY.key(model) or None)
        self.messages: list[dict[str, Any]] = []
        self._request: dict[str, Any] = {
            "model": model.name,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "tools": tools,
            "output_config": {"effort": effort},
            "cache_control": {"type": "ephemeral"},
        }
        if not model.name.startswith("claude-haiku"):
            # If a safety classifier declines a request, the API retries it on another model.
            self._request["betas"] = ["server-side-fallback-2026-07-01"]
            self._request["fallbacks"] = "default"

    def ask(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def send(self) -> Reply:
        try:
            response = self._client.beta.messages.create(messages=self.messages, **self._request)
        except anthropic.APIError as error:
            raise ModelError(LIBRARY.redact(str(error))) from error
        # Thinking blocks have to be sent back unchanged, so keep the reply as it came.
        self.messages.append({"role": "assistant", "content": response.content})
        reason = str(response.stop_reason)
        stop = {"end_turn": "end", "tool_use": "tools"}.get(reason, reason)
        usage = response.usage
        return Reply(
            "".join(block.text for block in response.content if block.type == "text").strip(),
            [Call(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"],
            stop,
            {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read": usage.cache_read_input_tokens or 0,
                "cache_write": usage.cache_creation_input_tokens or 0,
            },
            [block.to_dict() for block in response.content],
        )

    def answer(self, results: list[ToolResult]) -> None:
        content = []
        for result in results:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": result.call.id,
                "content": result.content,
            }
            if result.is_error:
                block["is_error"] = True
            content.append(block)
        self.messages.append({"role": "user", "content": content})


class _Http:
    """JSON requests to a provider, tried again when it is busy."""

    def __init__(self, model: Model):
        key = LIBRARY.key(model)
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=httpx.Timeout(600, connect=15),
        )

    def request(self, method: str, url: str, body: Any = None) -> dict[str, Any]:
        for attempt in range(_RETRIES + 1):
            wait = min(2.0**attempt, 20.0)
            try:
                response = self._client.request(method, url, json=body)
            except httpx.TransportError as error:
                problem = f"could not reach {url}: {error or type(error).__name__}"
            else:
                if response.is_success:
                    try:
                        found = response.json()
                    except ValueError as error:
                        raise ModelError(f"{url} did not answer with JSON") from error
                    if not isinstance(found, dict):
                        raise ModelError(f"{url} gave an unexpected answer")
                    return found
                problem = f"{response.status_code} from {url}: {_reason(response)}"
                if response.status_code not in _RETRY_STATUS:
                    raise ModelError(LIBRARY.redact(problem))
                after = response.headers.get("retry-after", "")
                if after.isdigit():
                    wait = min(float(after), 60.0)
            if attempt < _RETRIES:
                time.sleep(wait)
        raise ModelError(LIBRARY.redact(problem))


def _reason(response: httpx.Response) -> str:
    """The message inside an error reply, whichever shape it has."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:300].strip() or response.reason_phrase
    if isinstance(body, list) and body:
        body = body[0]
    error = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(error, dict):
        error = error.get("message", error)
    return str(error)[:600]


class ResponsesChat:
    """OpenAI's Responses API. Nothing is stored there: the whole history is sent each time."""

    def __init__(self, model: Model, system: str, tools: list[dict[str, Any]], effort: str):
        self._http = _Http(model)
        self._url = f"{model.url}/responses"
        self.items: list[dict[str, Any]] = []
        self._request: dict[str, Any] = {
            "model": model.name,
            "instructions": system,
            "tools": [
                {
                    "type": "function",
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                    # Strict mode does not allow optional arguments.
                    "strict": False,
                }
                for tool in tools
            ],
            "reasoning": {"effort": effort},
            "max_output_tokens": MAX_TOKENS,
            "store": False,
        }

    def ask(self, text: str) -> None:
        self.items.append({"role": "user", "content": text})

    def send(self) -> Reply:
        body = self._http.request("POST", self._url, {**self._request, "input": self.items})
        output = body.get("output") or []
        # Reasoning items have to go back unchanged and in order.
        self.items.extend(output)
        calls = [
            _call(item["call_id"], item["name"], item.get("arguments", ""))
            for item in output
            if item.get("type") == "function_call"
        ]
        parts = [
            part
            for item in output
            if item.get("type") == "message"
            for part in item.get("content") or []
        ]
        stop = "tools" if calls else "end"
        if body.get("status") == "incomplete":
            stop = (body.get("incomplete_details") or {}).get("reason") or "incomplete"
        elif body.get("status") == "failed":
            raise ModelError(str((body.get("error") or {}).get("message", "the request failed")))
        elif any(part.get("type") == "refusal" for part in parts):
            stop = "refusal"
        usage = body.get("usage") or {}
        details = usage.get("input_tokens_details") or {}
        read = details.get("cached_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        return Reply(
            "".join(part.get("text", "") for part in parts).strip(),
            calls,
            stop,
            {
                "input": max((usage.get("input_tokens") or 0) - read - written, 0),
                "output": usage.get("output_tokens") or 0,
                "cache_read": read,
                "cache_write": written,
            },
            [item for item in output if item.get("type") != "reasoning"],
        )

    def answer(self, results: list[ToolResult]) -> None:
        for result in results:
            self.items.append(
                {
                    "type": "function_call_output",
                    "call_id": result.call.id,
                    "output": result.content,
                }
            )


class CompletionsChat:
    """The Chat Completions format, which Gemini, OpenRouter, Ollama and many others accept."""

    def __init__(self, model: Model, system: str, tools: list[dict[str, Any]], effort: str):
        self._http = _Http(model)
        self._url = f"{model.url}/chat/completions"
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self._request: dict[str, Any] = {
            "model": model.name,
            "max_tokens": MAX_TOKENS,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["input_schema"],
                    },
                }
                for tool in tools
            ],
        }
        if PROVIDERS[model.provider].effort:
            self._request["reasoning_effort"] = "high" if effort == "xhigh" else effort

    def ask(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def send(self) -> Reply:
        body = self._http.request("POST", self._url, {**self._request, "messages": self.messages})
        if not body.get("choices"):
            raise ModelError(str(body.get("error") or "the reply was empty")[:600])
        choice = body["choices"][0]
        # Send back every field that came, apart from empty ones, which some servers reject.
        # Gemini refuses the next request if the signature inside a tool call is missing.
        message = {
            key: value
            for key, value in (choice.get("message") or {}).items()
            if value is not None and value != []
        }
        message["role"] = "assistant"
        calls = []
        for number, call in enumerate(message.get("tool_calls") or []):
            call["id"] = call.get("id") or f"call_{len(self.messages)}_{number}"
            function = call.get("function") or {}
            arguments = function.get("arguments") or ""
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments)
            calls.append(_call(call["id"], function.get("name") or "", arguments))
        self.messages.append(message)
        stop = choice.get("finish_reason") or "stop"
        if stop in ("stop", "tool_calls", "function_call"):
            stop = "tools" if calls else "end"
        usage = body.get("usage") or {}
        prompt = usage.get("prompt_tokens") or 0
        # Some servers leave thinking out of completion_tokens but not out of the total.
        output = max(usage.get("completion_tokens") or 0, (usage.get("total_tokens") or 0) - prompt)
        read = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        content = message.get("content")
        return Reply(
            content.strip() if isinstance(content, str) else "",
            calls,
            stop,
            {
                "input": max(prompt - read, 0),
                "output": output,
                "cache_read": read,
                "cache_write": 0,
            },
            {key: value for key, value in message.items() if key in ("content", "tool_calls")},
        )

    def answer(self, results: list[ToolResult]) -> None:
        for result in results:
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result.call.id,
                    "name": result.call.name,
                    "content": result.content,
                }
            )


Chat = MessagesChat | ResponsesChat | CompletionsChat


def open_chat(
    model: Model, system: str, tools: list[dict[str, Any]], effort: str, client: Any = None
) -> Chat:
    """Start a conversation. `client` replaces the Anthropic client, for tests."""
    api = PROVIDERS[model.provider].api
    if api == "messages":
        return MessagesChat(model, system, tools, effort, client)
    if api == "responses":
        return ResponsesChat(model, system, tools, effort)
    return CompletionsChat(model, system, tools, effort)


def list_models(model: Model) -> list[str]:
    """The model IDs that a provider offers to this key."""
    if model.provider == "anthropic":
        try:
            client = anthropic.Anthropic(api_key=LIBRARY.key(model) or None)
            return [found.id for found in client.models.list(limit=100)]
        except (anthropic.APIError, TypeError) as error:
            raise ModelError(LIBRARY.redact(str(error))) from error
    body = _Http(model).request("GET", f"{model.url}/models")
    found = [str(item.get("id", "")) for item in body.get("data") or [] if isinstance(item, dict)]
    return sorted(name.removeprefix("models/") for name in found if name)


def check(model: Model) -> None:
    """Fail early if the key or the name is wrong, before minutes of preparation."""
    provider = PROVIDERS[model.provider]
    missing = f"no API key for {provider.label}. Add it in the dashboard"
    if provider.key_env:
        missing += f", or set {provider.key_env[0]}"
    if model.provider == "anthropic":
        client = anthropic.Anthropic(api_key=LIBRARY.key(model) or None)
        try:
            client.models.retrieve(model.name)
        except TypeError as error:
            # The SDK looks in a few more places, and raises this when it finds nothing.
            raise ValueError(missing) from error
        except anthropic.AuthenticationError as error:
            raise ValueError("Anthropic rejected the API key") from error
        except anthropic.NotFoundError as error:
            raise ValueError(f"Anthropic has no model called {model.name}") from error
        except anthropic.APIError as error:
            raise ModelError(LIBRARY.redact(str(error))) from error
        return
    if provider.key_env and model.provider != "custom" and not LIBRARY.key(model):
        raise ValueError(missing)
    try:
        names = list_models(model)
    except ModelError as error:
        if str(error).startswith("404"):
            return  # Not every server lists its models.
        raise
    if model.provider == "ollama":
        names += [name.partition(":")[0] for name in names]
    if names and model.name not in names:
        raise ValueError(f"{provider.label} has no model called {model.name}")
