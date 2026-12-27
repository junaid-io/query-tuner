"""A local web page that shows saved results, and starts and stops benchmark runs.

It listens on this computer only. Each run is a separate `querytuner bench` process, so stopping
a run or a crash inside ClickHouse does not take the page down.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import threading
from base64 import b64encode
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .bench import summarize
from .chats import ModelError, list_models
from .models import HANDOVER, HEURISTIC, PROVIDERS, Library, Model, check_url

EFFORTS = ["low", "medium", "high", "xhigh"]
MAX_ATTEMPTS = 20
# As many as the chart has colours that can be told apart.
MAX_MODELS = 8
_LOG_LINES = 500
_STOP_SECONDS = 15
_HOSTS = {"127.0.0.1", "localhost"}
_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src data:; font-src data:; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)


def _load(path: Path) -> list[dict[str, Any]] | None:
    """The rows of one results file, or None if it is something else or is half written."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rows, list) or not rows:
        return None
    for row in rows:
        if not isinstance(row, dict) or not {"query", "model"} <= set(row):
            return None
        if not isinstance(row.get("speedup"), (int, float)) or row["speedup"] <= 0:
            return None
    return rows


def saved_runs(folder: Path) -> list[dict[str, Any]]:
    """Every results file in the folder, newest first."""
    runs = []
    for path in folder.rglob("*.json"):
        rows = _load(path)
        if rows is None:
            continue
        # Newest first, by when the run finished. A copied file has a newer date of its own.
        modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        finished = max((str(row.get("finished") or "") for row in rows), default="")
        runs.append(
            {
                "id": path.relative_to(folder).as_posix(),
                "finished": finished or modified.astimezone(UTC).isoformat("T", "seconds"),
                "summary": summarize(rows),
                "results": rows,
            }
        )
    return sorted(runs, key=lambda run: run["finished"], reverse=True)


class Runner:
    """Runs one benchmark at a time in another process and keeps the end of its output."""

    def __init__(self, arguments: list[str], out: Path, library: Library):
        self._arguments = arguments
        self._library = library
        self._out = out
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._log: deque[str] = deque(maxlen=_LOG_LINES)
        self._run: str | None = None
        self._total = 0
        self._stopping = False

    def _command(self, *extra: str) -> list[str]:
        return [sys.executable, "-m", "querytuner.cli", "bench", *self._arguments, *extra]

    def start(self, queries: list[str], models: list[str], effort: str, attempts: int) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise ValueError("a run is already in progress")
            # A folder for each run, so a new one never replaces results that cost money.
            name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
            self._run = f"{name}/benchmark.json"
            self._total = len(queries) * len(models)
            self._stopping = False
            self._log.clear()
            options: dict[str, Any] = {}
            if sys.platform == "win32":
                options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            self._process = subprocess.Popen(
                self._command(
                    *("--out", str(self._out / name)),
                    *("--effort", effort),
                    *("--max-attempts", str(attempts)),
                    *("--models", *models),
                    *("--queries", *queries),
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONIOENCODING": "utf-8",
                    HANDOVER: self._library.dump(),
                },
                **options,
            )
            threading.Thread(target=self._read, args=(self._process,), daemon=True).start()

    def _read(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            self._log.append(self._library.redact(line.rstrip()))
        process.wait()

    def stop(self, wait: bool = False) -> None:
        """Ask the run to stop, as Ctrl+C would. Kill it if it does not."""
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None:
                return
            self._stopping = True
            process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT))

        def finish() -> None:
            try:
                process.wait(_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()

        if wait:
            finish()
        else:
            threading.Thread(target=finish, daemon=True).start()

    def state(self) -> dict[str, Any]:
        process = self._process
        code = None if process is None else process.poll()
        return {
            "run": self._run,
            "total": self._total,
            "running": process is not None and code is None,
            "stopping": self._stopping,
            "exit_code": code,
            "log": list(self._log),
        }


def _chosen(body: dict[str, Any], key: str, allowed: list[str]) -> list[str]:
    picked = body.get(key)
    if not isinstance(picked, list) or not picked:
        raise ValueError(f"choose at least one of the {key}")
    unknown = [value for value in picked if value not in allowed]
    if unknown:
        raise ValueError(f"unknown {key}: {unknown}")
    return [value for value in allowed if value in picked]


def _text(body: dict[str, Any], key: str) -> str:
    value = body.get(key, "")
    if not isinstance(value, str) or len(value) > 1000:
        raise ValueError(f"{key} must be short text")
    return value


def page(data: dict[str, Any]) -> str:
    """The page with its first data inside. Escaped, so that no text in it can end the script."""
    package = files("querytuner")
    html = package.joinpath("dashboard.html").read_text(encoding="utf-8")
    for name in ("display", "mono"):
        font = b64encode(package.joinpath("fonts", f"{name}.woff2").read_bytes()).decode()
        html = html.replace(f"__FONT_{name.upper()}__", f"data:font/woff2;base64,{font}", 1)
    body = json.dumps(data, default=str).replace("<", "\\u003c")
    return html.replace("__QUERYTUNER_DATA__", body, 1)


class Dashboard:
    def __init__(
        self,
        title: str,
        queries: list[str],
        out: Path,
        runner: Runner,
        library: Library,
        effort: str,
        attempts: int,
    ):
        self.title = title
        self.queries = queries
        self.out = out
        self.runner = runner
        self.library = library
        self.effort = effort
        self.attempts = attempts
        self.token = secrets.token_urlsafe(32)

    def state(self) -> dict[str, Any]:
        return {"runs": saved_runs(self.out), "job": self.runner.state(), **self._models()}

    def _models(self) -> dict[str, Any]:
        """The models and providers to choose from. Says where a key comes from, never the key."""
        return {
            "models": [
                {
                    "id": model.id,
                    "label": model.label,
                    "provider": model.provider,
                    "price": model.price,
                    "url": model.base_url,
                }
                for model in self.library.all()
            ],
            "providers": [
                {
                    "id": provider.id,
                    "label": provider.label,
                    "key": self.library.key_source(provider.id),
                    "key_env": provider.key_env[0] if provider.key_env else None,
                }
                for provider in PROVIDERS.values()
            ],
        }

    def data(self, live: bool) -> dict[str, Any]:
        found: dict[str, Any] = {"title": self.title, "runs": saved_runs(self.out)}
        if live:
            found["live"] = {
                "token": self.token,
                "queries": self.queries,
                "max_models": MAX_MODELS,
                "efforts": EFFORTS,
                "effort": self.effort,
                "attempts": self.attempts,
                "max_attempts": MAX_ATTEMPTS,
                "langfuse_keys": bool(
                    os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
                ),
                "job": self.runner.state(),
                **self._models(),
            }
        else:
            # Names for the models in the results, for a page that is shared.
            found["labels"] = {model.id: model.label for model in self.library.all()}
        return found

    def set_key(self, body: dict[str, Any]) -> None:
        self.library.set_key(_text(body, "provider"), _text(body, "key"))

    def add_model(self, body: dict[str, Any]) -> dict[str, Any]:
        price = None
        if body.get("price") is not None:
            values = body["price"]
            if not isinstance(values, list) or len(values) != 2:
                raise ValueError("give both prices, or neither")
            if not all(type(value) in (int, float) for value in values):
                raise ValueError("prices must be numbers")
            # Without a cache price, assume cached input costs the same.
            price = (float(values[0]), float(values[1]), float(values[0]))
        model = self.library.add(
            _text(body, "provider"),
            _text(body, "name"),
            _text(body, "url"),
            _text(body, "key"),
            price,
        )
        return {"added": model.id}

    def find_models(self, body: dict[str, Any]) -> dict[str, Any]:
        """Ask a provider which models a key can use. A key typed here is not kept."""
        provider = _text(body, "provider")
        if provider not in PROVIDERS:
            raise ValueError("unknown provider")
        url = check_url(_text(body, "url")) if provider == "custom" else ""
        known = Model("", provider, "", "", None, url, _text(body, "key").strip())
        try:
            return {"names": list_models(known)}
        except ModelError as error:
            text = str(error)
            raise ValueError(text.replace(known.key, "[key]") if known.key else text) from None

    def start(self, body: dict[str, Any]) -> None:
        attempts = body.get("attempts")
        if type(attempts) is not int or not 1 <= attempts <= MAX_ATTEMPTS:
            raise ValueError(f"tests per query must be from 1 to {MAX_ATTEMPTS}")
        if body.get("effort") not in EFFORTS:
            raise ValueError("unknown effort")
        library = {model.id: model for model in self.library.all()}
        models = _chosen(body, "models", [HEURISTIC, *library])
        if len(models) > MAX_MODELS:
            raise ValueError(f"choose at most {MAX_MODELS} models")
        for name in models:
            provider = library[name].provider if name in library else ""
            if provider and provider != "custom" and not self.library.key_source(provider):
                raise ValueError(f"add an API key for {PROVIDERS[provider].label} first")
        self.runner.start(
            _chosen(body, "queries", self.queries),
            models,
            body["effort"],
            attempts,
        )

    def server(self, port: int) -> ThreadingHTTPServer:
        """Listen on this computer only. Port 0 picks a free one."""
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None: ...

            def _send(self, status: int, body: str, kind: str = "application/json") -> None:
                data = body.encode()
                self.send_response(status)
                self.send_header("Content-Type", f"{kind}; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", _POLICY)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)

            def _local(self) -> bool:
                """Refuse other host names, which a hostile site could point at this computer."""
                if urlsplit(f"//{self.headers.get('Host', '')}").hostname in _HOSTS:
                    return True
                self._send(403, json.dumps({"error": "open the dashboard at 127.0.0.1"}))
                return False

            def do_GET(self) -> None:
                if not self._local():
                    return
                path = unquote(urlsplit(self.path).path)
                if path == "/":
                    self._send(200, page(dashboard.data(live=True)), "text/html")
                elif path == "/api/state":
                    self._send(200, json.dumps(dashboard.state(), default=str))
                else:
                    self._send(404, json.dumps({"error": "not found"}))

            def do_POST(self) -> None:
                if not self._local():
                    return
                # Other sites can send requests here, but they can't read the token.
                token = self.headers.get("X-Querytuner-Token", "")
                if not secrets.compare_digest(token.encode(), dashboard.token.encode()):
                    self._send(403, json.dumps({"error": "reload the page and try again"}))
                    return
                actions: dict[str, Callable[[dict[str, Any]], dict[str, Any] | None]] = {
                    "/api/start": dashboard.start,
                    "/api/key": dashboard.set_key,
                    "/api/model": dashboard.add_model,
                    "/api/find": dashboard.find_models,
                    "/api/stop": lambda _: dashboard.runner.stop(),
                }
                action = actions.get(self.path)
                if action is None:
                    self._send(404, json.dumps({"error": "not found"}))
                    return
                try:
                    length = min(int(self.headers.get("Content-Length") or 0), 100_000)
                    body = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected an object")
                    answer = action(body) or {}
                except (ModelError, ValueError, OSError) as error:
                    text = dashboard.library.redact(str(error))
                    self._send(400, json.dumps({"error": text}))
                    return
                self._send(200, json.dumps({**dashboard.state(), **answer}, default=str))

        return ThreadingHTTPServer(("127.0.0.1", port), Handler)
