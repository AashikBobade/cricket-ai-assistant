"""Request-scoped structured logging helpers for Cricket AI."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

_LOG_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("cricket_log_context", default={})


@contextmanager
def bind_log_context(**values: Any) -> Iterator[None]:
    """Attach correlation metadata to all log records emitted in this context."""
    current = dict(_LOG_CONTEXT.get())
    current.update({key: value for key, value in values.items() if value not in (None, "")})
    token = _LOG_CONTEXT.set(current)
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)


def current_log_context() -> dict[str, Any]:
    return dict(_LOG_CONTEXT.get())


def log_event(logger: Any, event: str, **fields: Any) -> None:
    """Emit a named event whose fields are serialized into one JSONL record."""
    logger.info(event, extra={"event_name": event, "event_fields": fields})
