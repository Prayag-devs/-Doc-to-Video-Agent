"""Structured logging with run_id/step_id context and automatic secret redaction."""

from __future__ import annotations

import contextvars
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from app.services.secrets import redact_object, redact_text

_run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("doc2video_run_id", default=None)
_step_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("doc2video_step_id", default=None)
_extra_secrets_var: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "doc2video_extra_secrets", default=()
)


@contextmanager
def log_context(
    *,
    run_id: str | None = None,
    step_id: str | None = None,
    secrets: tuple[str, ...] | None = None,
) -> Iterator[None]:
    """Bind `run_id`, `step_id`, and temporary secrets to structured log records."""
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
    if run_id is not None:
        tokens.append((_run_id_var, _run_id_var.set(run_id)))
    if step_id is not None:
        tokens.append((_step_id_var, _step_id_var.set(step_id)))
    if secrets is not None:
        merged = tuple({*_extra_secrets_var.get(), *secrets})
        tokens.append((_extra_secrets_var, _extra_secrets_var.set(merged)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


class SecretRedactingFilter(logging.Filter):
    """Filter that injects run/step IDs and strips secrets from messages, args, and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        extra = _extra_secrets_var.get()
        if not hasattr(record, "run_id") or getattr(record, "run_id", None) is None:
            record.run_id = _run_id_var.get()
        if not hasattr(record, "step_id") or getattr(record, "step_id", None) is None:
            record.step_id = _step_id_var.get()

        # Pre-format message with args, redact, and clear args so downstream formatters never emit raw secrets.
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_text(rendered, extra)
        record.args = ()

        if record.exc_info:
            formatter = logging.Formatter()
            formatted_exc = formatter.formatException(record.exc_info)
            record.exc_text = redact_text(formatted_exc, extra)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text, extra)

        for key in list(record.__dict__.keys()):
            if key in {
                "name",
                "msg",
                "args",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "exc_info",
                "exc_text",
                "stack_info",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
                "message",
                "asctime",
            }:
                continue
            record.__dict__[key] = redact_object(record.__dict__[key], extra)
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Emit structured single-line JSON log lines with run_id and step_id."""

    def format(self, record: logging.LogRecord) -> str:
        extra = _extra_secrets_var.get()
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "run_id": getattr(record, "run_id", None),
            "step_id": getattr(record, "step_id", None),
            "message": redact_text(record.getMessage(), extra),
        }
        if record.exc_text:
            payload["exception"] = redact_text(record.exc_text, extra)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the `doc2video` logger hierarchy with redaction and structured JSON formatting."""
    logger = logging.getLogger("doc2video")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
    else:
        for existing in logger.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in existing.filters):
                existing.addFilter(SecretRedactingFilter())
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under `doc2video` with secret redaction ensured."""
    configure_logging()
    return logging.getLogger(f"doc2video.{name}")
