"""Secret placeholder management and redaction utilities."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel

SECRET_PLACEHOLDER_RE = re.compile(r"\{\{secret:([a-zA-Z0-9_.-]+)\}\}")
BEARER_OR_KEY_RE = re.compile(
    r"(?i)(?:bearer\s+[a-z0-9._\-+/=]{8,}|sk-[a-z0-9_-]{10,}|ts_[a-z0-9_-]{8,})"
)
REDACTED = "[REDACTED]"

_GLOBAL_LOCK = threading.Lock()
_GLOBAL_SECRETS: set[str] = set()


def register_global_secret(value: str | None) -> None:
    """Register a sensitive string (e.g., API key or credential) for global log redaction."""
    if value and len(value.strip()) >= 3:
        with _GLOBAL_LOCK:
            _GLOBAL_SECRETS.add(value)


def register_global_secrets(values: Iterable[str | None]) -> None:
    """Register multiple sensitive strings for global log redaction."""
    for value in values:
        register_global_secret(value)


def get_global_secrets() -> tuple[str, ...]:
    """Return registered global secrets sorted longest-first to avoid partial leakages."""
    with _GLOBAL_LOCK:
        return tuple(sorted(_GLOBAL_SECRETS, key=len, reverse=True))


def clear_global_secrets() -> None:
    """Clear registered global secrets (intended for test isolation)."""
    with _GLOBAL_LOCK:
        _GLOBAL_SECRETS.clear()


def redact_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact all known secrets and token patterns from a string."""
    if not text:
        return text
    result = BEARER_OR_KEY_RE.sub(REDACTED, text)
    candidates = sorted(
        {s for s in (*get_global_secrets(), *extra_secrets) if s and len(s) >= 3},
        key=len,
        reverse=True,
    )
    for secret in candidates:
        if secret in result:
            result = result.replace(secret, REDACTED)
    return result


def redact_object(value: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact sensitive values in strings, mappings, sequences, and models."""
    secrets_tuple = tuple(extra_secrets)
    if isinstance(value, str):
        return redact_text(value, secrets_tuple)
    if isinstance(value, BaseModel):
        return redact_object(value.model_dump(mode="python"), secrets_tuple)
    if isinstance(value, Mapping):
        return {k: redact_object(v, secrets_tuple) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_object(item, secrets_tuple) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_object(item, secrets_tuple) for item in value)
    return value


class SecretNotFoundError(KeyError):
    """Raised when a secret placeholder references an unregistered key."""


class SecretVault:
    """In-memory per-run secret store that resolves {{secret:key}} only at fill time."""

    def __init__(self, initial: Mapping[str, str] | None = None) -> None:
        self._secrets: dict[str, str] = {}
        if initial:
            self.register_many(initial)

    def register(self, key: str, value: str) -> str:
        """Store a secret under `key` and return its safe placeholder."""
        normalized = key.strip()
        if not normalized:
            raise ValueError("Secret key must be non-empty.")
        self._secrets[normalized] = value
        register_global_secret(value)
        return self.placeholder(normalized)

    def register_many(self, mapping: Mapping[str, str]) -> dict[str, str]:
        """Store multiple secrets and return a map of key -> placeholder."""
        return {k: self.register(k, v) for k, v in mapping.items()}

    @staticmethod
    def placeholder(key: str) -> str:
        """Return the canonical placeholder string for `key`."""
        return f"{{{{secret:{key}}}}}"

    @staticmethod
    def contains_placeholder(text: str | None) -> bool:
        """Return True if `text` contains a {{secret:...}} placeholder."""
        if not text:
            return False
        return bool(SECRET_PLACEHOLDER_RE.search(text))

    @staticmethod
    def extract_keys(text: str | None) -> list[str]:
        """Extract all secret placeholder keys referenced in `text`."""
        if not text:
            return []
        return SECRET_PLACEHOLDER_RE.findall(text)

    def has(self, key: str) -> bool:
        """Return True if `key` is registered in this vault."""
        return key in self._secrets

    def keys(self) -> tuple[str, ...]:
        """Return registered secret key names without exposing values."""
        return tuple(self._secrets.keys())

    def resolve_key(self, key: str) -> str:
        """Resolve a single secret key. Intended ONLY for browser fill/auth code."""
        if key not in self._secrets:
            raise SecretNotFoundError(f"Secret key {key!r} is not registered.")
        return self._secrets[key]

    def resolve_text(self, text: str) -> str:
        """Replace all {{secret:key}} placeholders in `text`. Intended ONLY at fill time."""

        def _replace(match: re.Match[str]) -> str:
            return self.resolve_key(match.group(1))

        return SECRET_PLACEHOLDER_RE.sub(_replace, text)

    def redact(self, text: str) -> str:
        """Redact any secret values held by this vault or globally registered."""
        return redact_text(text, self._secrets.values())

    def redact_obj(self, value: Any) -> Any:
        """Recursively redact any secret values held by this vault from `value`."""
        return redact_object(value, self._secrets.values())

    def __repr__(self) -> str:
        return f"SecretVault(keys={list(self._secrets.keys())!r})"

    def __str__(self) -> str:
        return self.__repr__()
