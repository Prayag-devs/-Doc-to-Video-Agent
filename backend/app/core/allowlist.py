"""Domain allowlist and action security policies."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urlparse

ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "goto",
        "click",
        "fill",
        "press",
        "select",
        "scroll",
        "wait_for",
        "assert",
        "pause",
        "chapter",
    }
)

IRREVERSIBLE_ACTION_KEYWORDS: tuple[str, ...] = (
    "delete",
    "remove account",
    "destroy",
    "pay",
    "purchase",
    "checkout",
    "submit-final",
    "submit final",
    "place order",
    "transfer",
    "wire",
)


class PolicyViolationError(PermissionError):
    """Raised when a URL domain, action type, or confirmation policy is violated."""


def is_domain_allowed(url: str, allowed_domains: Sequence[str]) -> bool:
    """Return True iff `url` uses http(s) and its hostname matches an allowed domain."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    normalized_allowed = [d.strip().lower().lstrip("*.").rstrip(".") for d in allowed_domains if d.strip()]
    if "*" in allowed_domains:
        return True
    return any(host == allowed or host.endswith(f".{allowed}") for allowed in normalized_allowed)


def validate_url_allowed(url: str, allowed_domains: Sequence[str]) -> str:
    """Validate `url` against `allowed_domains` and return the stripped URL."""
    cleaned = url.strip()
    if not is_domain_allowed(cleaned, allowed_domains):
        raise PolicyViolationError(f"URL {cleaned!r} is not permitted by ALLOWED_DOMAINS.")
    return cleaned


def is_irreversible_description(text: str) -> bool:
    """Return True when step text/intent describes an irreversible action."""
    lowered = text.lower()
    return any(keyword in lowered for keyword in IRREVERSIBLE_ACTION_KEYWORDS)


def validate_action_policy(
    action: str,
    *,
    description: str = "",
    confirmed: bool = False,
) -> None:
    """Validate that `action` is in ALLOWED_ACTIONS and irreversible actions are confirmed."""
    if action not in ALLOWED_ACTIONS:
        raise PolicyViolationError(f"Action {action!r} is not in ALLOWED_ACTIONS.")
    if is_irreversible_description(description) and not confirmed:
        raise PolicyViolationError(
            f"Irreversible action ({description!r}) requires the plan step to be explicitly confirmed."
        )
