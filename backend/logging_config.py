import logging
from logging.handlers import RotatingFileHandler

from backend.config import settings


def configure_logging() -> None:
    settings.ensure_dirs()
    root = logging.getLogger()
    if getattr(root, "_cricket_ai_configured", False):
        return

    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    app_handler = RotatingFileHandler(
        settings.log_dir / "app.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=4,
        encoding="utf-8",
    )
    app_handler.setFormatter(formatter)
    root.addHandler(app_handler)

    sql_handler = RotatingFileHandler(
        settings.log_dir / "sql.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=4,
        encoding="utf-8",
    )
    sql_handler.setFormatter(formatter)
    logging.getLogger("cricket.sql").addHandler(sql_handler)
    logging.getLogger("cricket.sql").propagate = True

    rag_handler = RotatingFileHandler(
        settings.log_dir / "rag.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=4,
        encoding="utf-8",
    )
    rag_handler.setFormatter(formatter)
    logging.getLogger("cricket.rag").addHandler(rag_handler)
    logging.getLogger("cricket.rag").propagate = True

    error_handler = RotatingFileHandler(
        settings.log_dir / "errors.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=4,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    root.addHandler(error_handler)
    setattr(root, "_cricket_ai_configured", True)
