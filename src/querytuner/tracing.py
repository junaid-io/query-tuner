"""Optional Langfuse tracing. Without Langfuse keys every call here does nothing."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class _Nothing:
    """Stands in for a Langfuse observation when tracing is off."""

    def update(self, **_: Any) -> None: ...

    def score_trace(self, **_: Any) -> None: ...


class Tracer:
    def __init__(self, client: Any = None):
        self.client = client

    @classmethod
    def from_env(cls) -> Tracer:
        if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
            return cls()
        from langfuse import get_client

        return cls(get_client())

    @property
    def enabled(self) -> bool:
        return self.client is not None

    @contextmanager
    def trace(self, name: str, tags: list[str], **fields: Any) -> Iterator[Any]:
        """The root observation for tuning one query."""
        if not self.enabled:
            yield _Nothing()
            return
        from langfuse import propagate_attributes

        with (
            propagate_attributes(trace_name=name, tags=tags),
            self.client.start_as_current_observation(name=name, as_type="agent", **fields) as span,
        ):
            yield span

    @contextmanager
    def step(self, name: str, kind: str, **fields: Any) -> Iterator[Any]:
        """A nested model call ("generation") or tool call ("tool")."""
        if not self.enabled:
            yield _Nothing()
            return
        with self.client.start_as_current_observation(name=name, as_type=kind, **fields) as span:
            yield span

    def flush(self) -> None:
        if self.enabled:
            self.client.flush()
