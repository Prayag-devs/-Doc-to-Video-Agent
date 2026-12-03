"""Tests proving secrets never reach logs, formatted exceptions, or vault representations."""

from __future__ import annotations

import io
import logging

from app.core.logging import SecretRedactingFilter, StructuredJsonFormatter, log_context
from app.services.secrets import REDACTED, SecretVault, clear_global_secrets


def test_secret_vault_never_leaks_and_resolves_only_on_demand() -> None:
    clear_global_secrets()
    vault = SecretVault({"password": "SuperSecretPassword!99", "api_token": "tok_live_abc123"})

    assert vault.placeholder("password") == "{{secret:password}}"
    assert "SuperSecretPassword!99" not in repr(vault)
    assert "SuperSecretPassword!99" not in str(vault)
    assert vault.resolve_text("pass={{secret:password}}") == "pass=SuperSecretPassword!99"

    redacted = vault.redact("Failed filling SuperSecretPassword!99 with tok_live_abc123")
    assert "SuperSecretPassword!99" not in redacted
    assert "tok_live_abc123" not in redacted
    assert REDACTED in redacted


def test_logger_redacts_secrets_in_messages_args_extra_and_exceptions() -> None:
    clear_global_secrets()
    secret_pw = "MyTopSecretPass#2026"
    secret_key = "sk-live-verysecretkeyvalue999"
    vault = SecretVault({"password": secret_pw})

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    handler.addFilter(SecretRedactingFilter())

    test_logger = logging.getLogger("doc2video.test_redaction")
    test_logger.handlers.clear()
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False

    with log_context(run_id="run-sec-1", step_id="step-2", secrets=(secret_key,)):
        test_logger.info("Typing %s using Authorization: Bearer %s", secret_pw, secret_key, extra={"raw": {"pw": secret_pw}})
        try:
            raise ValueError(f"Bad login with {secret_pw} and {secret_key}")
        except ValueError:
            test_logger.exception("Step exploded for %s", secret_pw)

    output = stream.getvalue()
    assert secret_pw not in output
    assert secret_key not in output
    assert "run-sec-1" in output
    assert "step-2" in output
    assert REDACTED in output
    assert vault.placeholder("password") == "{{secret:password}}"
