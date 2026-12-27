"""Database backends: an embedded engine (chDB) and a remote ClickHouse server."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

# Caches would make the second run of a query look faster than the first, so
# every measurement has to run with them off.
MEASUREMENT_SETTINGS = {
    "use_query_cache": 0,
    "use_query_condition_cache": 0,
}

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class DatabaseError(RuntimeError):
    """A query failed inside ClickHouse."""


@dataclass(frozen=True)
class Result:
    columns: list[str]
    rows: list[list[Any]]
    elapsed: float
    rows_read: int
    bytes_read: int


class Database(Protocol):
    def query(
        self, sql: str, database: str = "default", settings: dict[str, Any] | None = None
    ) -> Result: ...

    def command(self, sql: str) -> None: ...

    def close(self) -> None: ...


def identifier(name: str) -> str:
    """Return a name that is safe to place in SQL, or raise."""
    if not _IDENTIFIER.match(name):
        raise ValueError(f"unsupported identifier: {name!r}")
    return f"`{name}`"


def literal(value: str) -> str:
    """Quote a string for use in SQL."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _short(error: Exception) -> str:
    return str(error).strip().split("\n")[0][:600]


class ChdbDatabase:
    """ClickHouse running inside this process. Needs no server."""

    def __init__(self, path: str):
        from chdb import session

        os.makedirs(path, exist_ok=True)
        self._session = session.Session(path)
        for key, value in MEASUREMENT_SETTINGS.items():
            self.command(f"SET {key} = {value}")

    def query(
        self, sql: str, database: str = "default", settings: dict[str, Any] | None = None
    ) -> Result:
        text = sql.strip().rstrip(";")
        if settings:
            text += "\nSETTINGS " + ", ".join(f"{k} = {v}" for k, v in settings.items())
        self.command(f"USE {identifier(database)}")
        try:
            raw = self._session.query(text, "JSONCompact")
        except Exception as error:
            raise DatabaseError(_short(error)) from error
        body = json.loads(raw.data())
        return Result(
            columns=[column["name"] for column in body["meta"]],
            rows=body["data"],
            elapsed=float(body["statistics"]["elapsed"]),
            rows_read=int(body["statistics"]["rows_read"]),
            bytes_read=int(body["statistics"]["bytes_read"]),
        )

    def command(self, sql: str) -> None:
        try:
            self._session.query(sql)
        except Exception as error:
            raise DatabaseError(_short(error)) from error

    def close(self) -> None:
        self._session.close()


class ServerDatabase:
    """A ClickHouse server or ClickHouse Cloud service, over HTTP."""

    def __init__(self, host: str, port: int, username: str, password: str, secure: bool):
        self._options: dict[str, Any] = {
            "host": host,
            "port": port,
            "username": username,
            "password": password,
            "secure": secure,
        }
        self._clients: dict[str, Any] = {}

    @classmethod
    def from_env(cls) -> ServerDatabase:
        secure = os.environ.get("CLICKHOUSE_SECURE", "true").lower() == "true"
        return cls(
            host=os.environ["CLICKHOUSE_HOST"],
            port=int(os.environ.get("CLICKHOUSE_PORT") or ("8443" if secure else "8123")),
            username=os.environ.get("CLICKHOUSE_USER", "default"),
            password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
            secure=secure,
        )

    def _client(self, database: str) -> Any:
        if database not in self._clients:
            import clickhouse_connect

            self._clients[database] = clickhouse_connect.get_client(
                database=database, settings=dict(MEASUREMENT_SETTINGS), **self._options
            )
        return self._clients[database]

    def query(
        self, sql: str, database: str = "default", settings: dict[str, Any] | None = None
    ) -> Result:
        identifier(database)
        try:
            result = self._client(database).query(sql.strip().rstrip(";"), settings=settings)
        except Exception as error:
            raise DatabaseError(_short(error)) from error
        summary = result.summary
        return Result(
            columns=list(result.column_names),
            rows=[list(row) for row in result.result_rows],
            elapsed=int(summary.get("elapsed_ns", 0)) / 1e9,
            rows_read=int(summary.get("read_rows", 0)),
            bytes_read=int(summary.get("read_bytes", 0)),
        )

    def command(self, sql: str) -> None:
        try:
            self._client("default").command(sql)
        except Exception as error:
            raise DatabaseError(_short(error)) from error

    def close(self) -> None:
        for client in self._clients.values():
            client.close()


def connect(local_path: str) -> Database:
    """Use the server in CLICKHOUSE_HOST if it is set, otherwise embedded ClickHouse."""
    if os.environ.get("CLICKHOUSE_HOST"):
        return ServerDatabase.from_env()
    return ChdbDatabase(local_path)
