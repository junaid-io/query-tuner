"""Which models can be used, what they cost, and where their API keys come from.

Keys come from environment variables, or from the dashboard, which keeps them in memory and hands
them to the runs it starts. They are never written to disk.
"""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

HEURISTIC = "heuristic"
DEFAULT_MODEL = "claude-opus-5-6"
# The dashboard passes added keys and models to a run in this variable.
HANDOVER = "QUERYTUNER_ADDED"

Price = tuple[float, float, float]


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    # Which API it speaks: "messages" (Anthropic), "responses" (OpenAI), or "chat", which is the
    # OpenAI Chat Completions format that most other providers copy.
    api: str
    base_url: str
    key_env: tuple[str, ...] = ()
    # Whether it takes reasoning_effort. Some servers reject settings they do not know.
    effort: bool = False


PROVIDERS = {
    provider.id: provider
    for provider in [
        Provider("anthropic", "Anthropic", "messages", "", ("ANTHROPIC_API_KEY",), True),
        # OpenAI's current models refuse tools in Chat Completions unless reasoning is off.
        Provider(
            "openai",
            "OpenAI",
            "responses",
            "https://api.openai.com/v1",
            ("OPENAI_API_KEY",),
            True,
        ),
        Provider(
            "google",
            "Google",
            "chat",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            True,
        ),
        Provider(
            "openrouter",
            "OpenRouter",
            "chat",
            "https://openrouter.ai/api/v1",
            ("OPENROUTER_API_KEY",),
        ),
        Provider("xai", "xAI", "chat", "https://api.x.ai/v1", ("XAI_API_KEY",)),
        Provider("mistral", "Mistral", "chat", "https://api.mistral.ai/v1", ("MISTRAL_API_KEY",)),
        Provider(
            "deepseek", "DeepSeek", "chat", "https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",)
        ),
        Provider("groq", "Groq", "chat", "https://api.groq.com/openai/v1", ("GROQ_API_KEY",)),
        Provider("ollama", "Ollama (on this computer)", "chat", "http://localhost:11434/v1"),
        Provider("custom", "Another endpoint", "chat", "", ("QUERYTUNER_API_KEY",)),
    ]
}


@dataclass(frozen=True)
class Model:
    id: str
    provider: str
    # The name the provider knows it by.
    name: str
    label: str
    # US dollars per million tokens: input, output, cache read. None if unknown.
    price: Price | None = None
    base_url: str = ""
    # Only for an endpoint of its own. Other keys belong to the provider.
    key: str = ""

    @property
    def url(self) -> str:
        return (self.base_url or PROVIDERS[self.provider].base_url).rstrip("/")


# Prices from each provider's own page, checked 2026-12-26. Writing to the cache costs 1.25x the
# input price at Anthropic and OpenAI. gemini-3.8-flash is half price until 2026-12-31.
CATALOG = {
    model.id: model
    for model in [
        Model(name, provider, name, label, price)
        for provider, name, label, price in [
            ("anthropic", "claude-opus-5-6", "Claude Opus 5.6", (4.00, 20.00, 0.20)),
            ("anthropic", "claude-sonnet-5-6", "Claude Sonnet 5.6", (2.00, 10.00, 0.10)),
            ("anthropic", "claude-haiku-5-5", "Claude Haiku 5.5", (0.10, 0.50, 0.01)),
            ("openai", "gpt-6.3-astra", "GPT-6.3 Astra", (8.00, 40.00, 0.40)),
            ("openai", "gpt-6.2-sol", "GPT-6.2 Sol", (2.00, 10.00, 0.10)),
            ("openai", "gpt-6.1-terra", "GPT-6.1 Terra", (1.00, 5.00, 0.05)),
            ("openai", "gpt-6-luna", "GPT-6 Luna", (0.10, 0.50, 0.01)),
            ("google", "gemini-4-carbon", "Gemini 4 Carbon", (4.00, 20.00, 0.20)),
            ("google", "gemini-4-neon", "Gemini 4 Neon", (3.00, 15.00, 0.15)),
            ("google", "gemini-3.8-flash", "Gemini 3.8 Flash", (1.50, 7.50, 0.15)),
        ]
    ]
}
# Claude Haiku 5.5 costs five times as much for prompts over this many tokens.
HAIKU_LONG_PROMPT = 100_000

_FAMILIES = {"claude-": "anthropic", "gpt-": "openai", "gemini-": "google"}


def cost(price: Price | None, usage: dict[str, int], model: str = "") -> float | None:
    """Estimated price of one request, or None if the price of the model is unknown."""
    if price is None:
        return None
    price_in, price_out, price_read = price
    prompt = usage["input"] + usage["cache_write"] + usage["cache_read"]
    scale = 5 if model == "claude-haiku-5-5" and prompt > HAIKU_LONG_PROMPT else 1
    return (
        scale
        * (
            usage["input"] * price_in
            + usage["cache_write"] * price_in * 1.25
            + usage["cache_read"] * price_read
            + usage["output"] * price_out
        )
        / 1_000_000
    )


def check_url(url: str) -> str:
    """A key must not travel unencrypted, except to this computer or the local network."""
    parts = urlsplit(url.strip())
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or not host or parts.username or parts.query:
        raise ValueError("the address must look like https://example.com/v1")
    if parts.scheme == "http" and host != "localhost":
        try:
            local = ipaddress.ip_address(host).is_private
        except ValueError:
            local = False
        if not local:
            raise ValueError("use https, or the key would be sent unencrypted")
    return url.strip().rstrip("/")


class Library:
    """The catalog, plus the keys and models that were added while running."""

    def __init__(self) -> None:
        self._keys: dict[str, str] = {}
        self._added: dict[str, Model] = {}

    def set_key(self, provider: str, key: str) -> None:
        if provider not in PROVIDERS or provider == "custom":
            raise ValueError("unknown provider")
        key = key.strip()
        if any(ch.isspace() or not ch.isprintable() for ch in key):
            raise ValueError("that does not look like an API key")
        if key:
            self._keys[provider] = key
        else:
            self._keys.pop(provider, None)

    def key(self, model: Model) -> str:
        if model.key:
            return model.key
        if model.provider in self._keys:
            return self._keys[model.provider]
        names = PROVIDERS[model.provider].key_env
        return next((os.environ[name] for name in names if os.environ.get(name)), "")

    def key_source(self, provider: str) -> str | None:
        """Where the key comes from, without the key: "added", "terminal", "none needed" or None."""
        if provider in self._keys:
            return "added"
        names = PROVIDERS[provider].key_env
        if not names:
            return "none needed"
        return "terminal" if any(os.environ.get(name) for name in names) else None

    def add(
        self,
        provider: str,
        name: str,
        base_url: str = "",
        key: str = "",
        price: Price | None = None,
    ) -> Model:
        name = name.strip()
        if provider not in PROVIDERS:
            raise ValueError("unknown provider")
        if not name or len(name) > 200 or any(ch.isspace() or not ch.isprintable() for ch in name):
            raise ValueError("enter the model's ID, as the provider writes it")
        if price is not None and not all(0 <= value < 10_000 for value in price):
            raise ValueError("prices are in US dollars per million tokens")
        own_key = ""
        if provider == "custom":
            base_url = check_url(base_url)
            own_key = key.strip()
        else:
            base_url = ""
            if key.strip():
                self.set_key(provider, key)
        if provider in _FAMILIES.values() and name in CATALOG:
            return CATALOG[name]
        if provider == "ollama" and price is None:
            price = (0.0, 0.0, 0.0)
        model = Model(f"{provider}/{name}", provider, name, name, price, base_url, own_key)
        self._added[model.id] = model
        return model

    def all(self) -> list[Model]:
        return [*CATALOG.values(), *self._added.values()]

    def find(self, model: str) -> Model:
        """Look up a model: from the catalog, added, a known family, or as "provider/name"."""
        if model in self._added:
            return self._added[model]
        if model in CATALOG:
            return CATALOG[model]
        for prefix, provider in _FAMILIES.items():
            if model.startswith(prefix):
                return Model(model, provider, model, model)
        provider, _, name = model.partition("/")
        if name and provider == "custom":
            base_url = os.environ.get("QUERYTUNER_BASE_URL", "")
            if not base_url:
                raise ValueError("set QUERYTUNER_BASE_URL to the address of the endpoint")
            return Model(model, provider, name, name, None, check_url(base_url))
        if name and provider in PROVIDERS:
            return Model(model, provider, name, name, (0, 0, 0) if provider == "ollama" else None)
        raise ValueError(f"unknown model {model}. Use a listed name, or provider/name")

    def secrets(self) -> list[str]:
        """Every key in use, so that they can be removed from text."""
        names = [name for provider in PROVIDERS.values() for name in provider.key_env]
        found = [*self._keys.values(), *(model.key for model in self._added.values())]
        found += [os.environ.get(name, "") for name in names]
        return [key for key in found if len(key) >= 6]

    def redact(self, text: str) -> str:
        for key in self.secrets():
            text = text.replace(key, "[key]")
        return text

    def dump(self) -> str:
        """Everything that was added, keys included. Only for the environment of a run."""
        return json.dumps(
            {"keys": self._keys, "models": [vars(model) for model in self._added.values()]}
        )

    def load_handover(self) -> None:
        """Take what the dashboard passed on, and remove it from the environment."""
        raw = os.environ.pop(HANDOVER, "")
        if not raw:
            return
        body: dict[str, Any] = json.loads(raw)
        self._keys.update(body["keys"])
        for fields in body["models"]:
            price = fields["price"]
            model = Model(**{**fields, "price": tuple(price) if price else None})
            self._added[model.id] = model


LIBRARY = Library()
