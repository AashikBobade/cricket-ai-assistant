"""Build a small, data-derived player inventory for entity resolution."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.config import settings

logger = logging.getLogger("cricket.entities")


def generated_catalog_path() -> Path:
    return settings.data_dir / "cricket_entities.generated.json"


def refresh_player_catalog(limit: int = 200) -> dict[str, Any]:
    """Write up to ``limit`` recently active players from imported Cricsheet data.

    This file contains names and appearance metadata only; it never caches player
    statistics, rankings, or current team affiliations.
    """
    from backend import db
    from backend.services import dataset_store

    limit = max(100, min(int(limit), 200))
    datasets = db.list_datasets()
    fingerprint = "|".join(
        f"{item.get('dataset_id')}:{item.get('imported_at')}:{item.get('matches_count')}:{item.get('deliveries_count')}"
        for item in datasets
    )
    existing_path = generated_catalog_path()
    if existing_path.exists():
        try:
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            if (
                existing.get("dataset_fingerprint") == fingerprint
                and int(existing.get("player_limit", 0)) == limit
            ):
                return existing
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            logger.debug("PLAYER_CATALOG_CACHE_INVALID", exc_info=True)

    players = dataset_store.player_catalog(limit=limit)
    payload = {
        "schema_version": 1,
        "source": "deliveries_all",
        "dataset_fingerprint": fingerprint,
        "player_limit": limit,
        "players": players,
    }
    path = generated_catalog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    logger.info("PLAYER_CATALOG_REFRESHED players=%s path=%s", len(players), path)
    return payload


def read_player_catalog() -> list[dict[str, Any]]:
    path = generated_catalog_path()
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("players", [])
        return items if isinstance(items, list) else []
    except (OSError, json.JSONDecodeError, TypeError):
        logger.warning("PLAYER_CATALOG_READ_FAILED path=%s", path, exc_info=True)
        return []
