"""Single-file structured logging configuration for Cricket AI."""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import settings
from backend.observability import current_log_context


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        context = current_log_context()
        for key in ("request_id", "conversation_id", "mode"):
            if not getattr(record, key, None) and context.get(key) is not None:
                setattr(record, key, context[key])
        return True


class JsonLineFormatter(logging.Formatter):
    """Serialize every event to one searchable JSON line."""

    _base_fields = {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "message", "event_name", "event_fields",
    }

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        event = getattr(record, "event_name", None) or (message.split(" ", 1)[0] if message else "LOG")
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": event,
            "message": message,
            "source": f"{record.module}.{record.funcName}:{record.lineno}",
            "thread": record.threadName,
        }
        for key in ("request_id", "conversation_id", "mode"):
            value = getattr(record, key, None)
            if value not in (None, ""):
                payload[key] = value
        event_fields = getattr(record, "event_fields", None)
        if isinstance(event_fields, dict):
            for key, value in event_fields.items():
                if key not in {"timestamp", "level", "logger", "event", "message"}:
                    payload[key] = value
        # Preserve structured extra attributes emitted by third-party adapters.
        for key, value in record.__dict__.items():
            if key not in self._base_fields and key not in payload and not key.startswith("_"):
                if key in {"request_id", "conversation_id", "mode"}:
                    continue
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))


def configure_logging(force: bool = True) -> Path:
    """Route app, SQL, planner, RAG and dependency logs into one rotating file."""
    settings.ensure_dirs()
    log_path = Path(settings.log_dir) / "cricket-ai.log"
    level = getattr(logging, str(settings.log_level).upper(), logging.INFO)

    root = logging.getLogger()
    if force or not getattr(root, "_cricket_ai_configured", False):
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        context_filter = RequestContextFilter()
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
            delay=False,
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(JsonLineFormatter())
        file_handler.addFilter(context_filter)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s",
            datefmt="%H:%M:%S",
        ))
        console_handler.addFilter(context_filter)

        root.setLevel(level)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        root._cricket_ai_configured = True  # type: ignore[attr-defined]

    # Ensure every current and future sublogger in the app/dependency namespaces
    # shares the root handlers. This catches nested names such as cricket.rag.*
    # without needing to maintain a list of individual modules.
    managed_prefixes = (
        "backend", "cricket", "uvicorn", "fastapi", "starlette",
        "httpx", "httpcore", "qdrant_client",
    )
    for name, child in list(root.manager.loggerDict.items()):
        if not isinstance(child, logging.Logger) or not name.startswith(managed_prefixes):
            continue
        child.handlers.clear()
        child.propagate = True
        if name.startswith(("httpx", "httpcore", "qdrant_client")):
            child.setLevel(max(level, logging.WARNING))
        else:
            child.setLevel(logging.NOTSET)
    for name in managed_prefixes:
        child = logging.getLogger(name)
        child.handlers.clear()
        child.propagate = True
        if name.startswith(("httpx", "httpcore", "qdrant_client")):
            child.setLevel(max(level, logging.WARNING))
        else:
            child.setLevel(logging.NOTSET)

    logging.captureWarnings(True)
    return log_path
