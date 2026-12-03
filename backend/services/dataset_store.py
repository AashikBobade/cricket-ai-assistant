"""Versioned cricket dataset storage. Imports append immutable dataset snapshots."""

import hashlib
import json
import logging
import re
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from backend import db
from backend.config import settings

logger = logging.getLogger("cricket.datasets")
BOWLER_CREDITED_DISMISSALS = {
    "bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    name = re.sub(r"\s+", " ", Path(value).stem).strip()
    return name[:100] or "Cricket dataset"


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    try:
        return bool(value) if pd.notna(value) else False
    except (TypeError, ValueError):
        return False


def _match_fingerprint(matches: pd.DataFrame) -> str:
    fields = [name for name in ("match_id", "match_date", "competition", "season", "team1", "team2") if name in matches]
    rows = matches[fields].fillna("").astype(str).sort_values(fields).to_dict(orient="records")
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalise_delivery_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add reliable derived delivery flags and metrics to current or legacy rows."""
    frame = frame.copy()
    if "extras_json" not in frame:
        frame["extras_json"] = "{}"
    if "wickets_json" not in frame:
        frame["wickets_json"] = "[]"
    if "wicket_kinds_json" not in frame:
        frame["wicket_kinds_json"] = "[]"

    extras_values: list[dict[str, Any]] = []
    kinds_values: list[list[str]] = []
    wicket_counts: list[int] = []
    bowler_wickets: list[int] = []
    is_wide_values: list[bool] = []
    is_no_ball_values: list[bool] = []
    for _, row in frame.iterrows():
        extras = _json_dict(row.get("extras_json"))
        wickets = _json_list(row.get("wickets_json"))
        kinds = [
            str(item.get("kind", "")).strip().lower()
            for item in wickets if isinstance(item, dict)
        ]
        if not kinds:
            kinds = [str(x).strip().lower() for x in _json_list(row.get("wicket_kinds_json"))]
        legacy_value = row.get("wicket_kind")
        legacy_kind = "" if legacy_value is None or pd.isna(legacy_value) else str(legacy_value).strip().lower()
        if not kinds and legacy_kind:
            kinds = [legacy_kind]
        extras_values.append(extras)
        kinds_values.append(kinds)
        legacy_is_wicket = _truthy(row.get("is_wicket", False))
        wicket_counts.append(max(len(wickets), len(kinds), int(legacy_is_wicket)))
        bowler_wickets.append(sum(kind in BOWLER_CREDITED_DISMISSALS for kind in kinds))
        is_wide_values.append("wides" in extras or _truthy(row.get("is_wide", False)))
        is_no_ball_values.append("noballs" in extras or _truthy(row.get("is_no_ball", False)))

    frame["is_wide"] = is_wide_values
    frame["is_no_ball"] = is_no_ball_values
    frame["is_legal_delivery"] = [not w and not n for w, n in zip(is_wide_values, is_no_ball_values)]
    # Official scorecard convention: wides are not balls faced; a no-ball can be faced.
    frame["balls_faced"] = [0 if wide else 1 for wide in is_wide_values]
    frame["wicket_count"] = wicket_counts
    frame["bowler_wickets"] = bowler_wickets
    frame["wicket_kinds_json"] = [json.dumps(kinds) for kinds in kinds_values]

    if "total_runs" in frame.columns:
        total = pd.to_numeric(frame["total_runs"], errors="coerce").fillna(0)
    else:
        batter = pd.to_numeric(frame.get("batter_runs", pd.Series(0, index=frame.index)), errors="coerce").fillna(0)
        extras = pd.to_numeric(frame.get("extras_runs", pd.Series(0, index=frame.index)), errors="coerce").fillna(0)
        total = batter + extras
    byes = [float(item.get("byes", 0) or 0) for item in extras_values]
    legbyes = [float(item.get("legbyes", 0) or 0) for item in extras_values]
    penalty = [float(item.get("penalty", 0) or 0) for item in extras_values]
    frame["bowler_runs_conceded"] = total - pd.Series(byes) - pd.Series(legbyes) - pd.Series(penalty)
    frame["is_wicket"] = [count > 0 for count in wicket_counts]
    return frame


def _append_frames(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    path = settings.cricket_db
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), config={
        "enable_external_access": "false",
        "memory_limit": settings.duckdb_memory_limit,
        "threads": str(settings.duckdb_threads),
    })
    try:
        con.begin()
        con.register("_incoming_matches", matches)
        con.register("_incoming_deliveries", deliveries)
        con.execute(
            "CREATE TABLE IF NOT EXISTS matches_all AS SELECT * FROM _incoming_matches WHERE 1=0"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS deliveries_all AS SELECT * FROM _incoming_deliveries WHERE 1=0"
        )
        # Evolve tables additively if a future parser adds columns.
        for target, incoming in (("matches_all", "_incoming_matches"), ("deliveries_all", "_incoming_deliveries")):
            existing = {r[0].lower() for r in con.execute(f"DESCRIBE {target}").fetchall()}
            incoming_cols = con.execute(f"DESCRIBE {incoming}").fetchall()
            for col in incoming_cols:
                if col[0].lower() not in existing:
                    con.execute(f'ALTER TABLE {target} ADD COLUMN "{col[0]}" {col[1]}')
        con.execute("INSERT INTO matches_all BY NAME SELECT * FROM _incoming_matches")
        con.execute("INSERT INTO deliveries_all BY NAME SELECT * FROM _incoming_deliveries")
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        try:
            con.unregister("_incoming_matches")
            con.unregister("_incoming_deliveries")
        except Exception:
            pass
        con.close()


def _dataset_summary(matches: pd.DataFrame) -> tuple[list[str], list[str], str | None, str | None]:
    competitions = sorted({str(x) for x in matches.get("competition", pd.Series(dtype=str)).dropna() if str(x).strip()})
    seasons = sorted({str(x) for x in matches.get("season", pd.Series(dtype=str)).dropna() if str(x).strip()})
    dates = pd.to_datetime(matches.get("match_date", pd.Series(dtype=str)), errors="coerce").dropna()
    start = dates.min().date().isoformat() if not dates.empty else None
    end = dates.max().date().isoformat() if not dates.empty else None
    return competitions, seasons, start, end


def import_cricsheet_zip(
    zip_path: Path,
    dataset_name: str | None = None,
    source_filename: str | None = None,
    source_url: str | None = None,
    source_license: str | None = None,
    retrieved_at: str | None = None,
) -> dict[str, Any]:
    from backend.domains.cricket.ingest_cricsheet import parse_zip_to_frames

    digest = _sha256(zip_path)
    existing = db.dataset_by_hash(digest)
    if existing:
        return {"already_imported": True, **existing}

    matches, deliveries = parse_zip_to_frames(zip_path)
    if matches.empty or deliveries.empty:
        raise ValueError("The archive did not contain valid Cricsheet match/delivery data.")

    source_filename = source_filename or zip_path.name
    fingerprint = _match_fingerprint(matches)
    existing_fingerprint = db.dataset_by_fingerprint(fingerprint)
    if existing_fingerprint:
        return {"already_imported": True, **existing_fingerprint}

    dataset_id = str(uuid.uuid4())
    name = (dataset_name or _safe_name(source_filename)).strip()[:100]
    matches = matches.copy()
    deliveries = _normalise_delivery_frame(deliveries)
    matches["dataset_id"] = dataset_id
    matches["dataset_name"] = name
    deliveries["dataset_id"] = dataset_id
    deliveries["dataset_name"] = name

    archives = settings.data_dir / "cricket" / "dataset_archives"
    archives.mkdir(parents=True, exist_ok=True)
    archive_path = archives / f"{digest[:12]}_{Path(source_filename).name}"
    if not archive_path.exists():
        shutil.copy2(zip_path, archive_path)

    _append_frames(matches, deliveries)
    competitions, seasons, start, end = _dataset_summary(matches)
    record = {
        "dataset_id": dataset_id,
        "dataset_name": name,
        "source_filename": source_filename,
        "source_sha256": digest,
        "match_fingerprint": fingerprint,
        "source_type": "cricsheet_zip",
        "source_url": source_url,
        "source_license": source_license or "Open Data Commons Attribution License",
        "retrieved_at": retrieved_at or datetime.now(timezone.utc).isoformat(),
        "ingestion_version": "cricsheet_json_event_metadata_v1",
        "matches_count": len(matches),
        "deliveries_count": len(deliveries),
        "competitions": competitions,
        "seasons": seasons,
        "start_date": start,
        "end_date": end,
        "source_path": str(archive_path),
    }
    try:
        db.add_dataset(record)
    except Exception:
        # Keep the DuckDB catalogue and SQLite registry consistent if metadata commit fails.
        con = duckdb.connect(str(settings.cricket_db))
        try:
            con.execute("DELETE FROM matches_all WHERE dataset_id = ?", [dataset_id])
            con.execute("DELETE FROM deliveries_all WHERE dataset_id = ?", [dataset_id])
        finally:
            con.close()
        raise
    logger.info(
        "DATASET_IMPORTED dataset_id=%s name=%s matches=%s deliveries=%s competitions=%s",
        dataset_id, name, len(matches), len(deliveries), competitions,
    )
    try:
        from backend.entities.catalog import refresh_player_catalog
        refresh_player_catalog(limit=200)
    except Exception:
        logger.exception("PLAYER_CATALOG_REFRESH_FAILED_AFTER_IMPORT dataset_id=%s", dataset_id)
    return {"already_imported": False, **record}


def _legacy_dataset_name(database_path: Path, competitions: list[str]) -> str:
    """Build a display name from imported metadata without league-specific branches."""
    suffix = "legacy backup" if "backup" in database_path.name.lower() else "legacy snapshot"
    labels = sorted({str(value).strip() for value in competitions if str(value).strip()})
    if len(labels) == 1:
        label = labels[0]
    elif labels:
        label = f"{labels[0]} + {len(labels) - 1} other competitions"
    else:
        label = "Cricket historical dataset"
    return f"{label} ({suffix})"


def migrate_legacy_datasets() -> list[dict[str, Any]]:
    """Copy the current and optional pre-overwrite legacy catalogs into versioned tables.

    This never modifies or deletes the old DuckDB files. A backup catalog is imported
    before the current catalog so prior imports can be retained when the user made one.
    """
    imported: list[dict[str, Any]] = []
    backup_path = settings.legacy_db.with_name("catalog_v1_backup.duckdb")
    candidates = [p for p in (backup_path, settings.legacy_db) if p.exists()]
    known_hashes = {d.get("source_sha256") for d in db.list_datasets() if d.get("source_sha256")}
    known_fingerprints = {d.get("match_fingerprint") for d in db.list_datasets() if d.get("match_fingerprint")}
    for source in candidates:
        digest = _sha256(source)
        if digest in known_hashes:
            continue
        source_con = duckdb.connect(str(source), read_only=True)
        try:
            table_names = {r[0] for r in source_con.execute("SHOW TABLES").fetchall()}
            if not {"matches", "deliveries"}.issubset(table_names):
                logger.warning("LEGACY_CATALOG_SKIPPED path=%s tables=%s", source, sorted(table_names))
                continue
            matches = source_con.execute("SELECT * FROM matches").fetchdf()
            deliveries = source_con.execute("SELECT * FROM deliveries").fetchdf()
        finally:
            source_con.close()
        if matches.empty:
            continue
        fingerprint = _match_fingerprint(matches)
        if db.is_legacy_dataset_tombstoned(digest, fingerprint):
            logger.info("LEGACY_DATASET_TOMBSTONED_SKIP path=%s", source)
            continue
        if fingerprint in known_fingerprints:
            logger.info("LEGACY_DATASET_DUPLICATE_SKIPPED path=%s", source)
            continue
        dataset_id = str(uuid.uuid4())
        competitions, seasons, start, end = _dataset_summary(matches)
        name = _legacy_dataset_name(source, competitions)
        matches["dataset_id"] = dataset_id
        matches["dataset_name"] = name
        deliveries = _normalise_delivery_frame(deliveries)
        deliveries["dataset_id"] = dataset_id
        deliveries["dataset_name"] = name
        _append_frames(matches, deliveries)
        record = {
            "dataset_id": dataset_id,
            "dataset_name": name,
            "source_filename": source.name,
            "source_sha256": digest,
            "match_fingerprint": fingerprint,
            "source_type": "legacy_catalog_snapshot",
            "matches_count": len(matches),
            "deliveries_count": len(deliveries),
            "competitions": competitions,
            "seasons": seasons,
            "start_date": start,
            "end_date": end,
            "source_path": str(source),
            "notes": "Migrated copy; original legacy DuckDB file was left unchanged.",
        }
        try:
            db.add_dataset(record)
        except Exception:
            con = duckdb.connect(str(settings.cricket_db))
            try:
                con.execute("DELETE FROM matches_all WHERE dataset_id = ?", [dataset_id])
                con.execute("DELETE FROM deliveries_all WHERE dataset_id = ?", [dataset_id])
            finally:
                con.close()
            raise
        imported.append(record)
        known_hashes.add(digest)
        known_fingerprints.add(fingerprint)
        logger.info(
            "LEGACY_DATASET_MIGRATED path=%s name=%s matches=%s deliveries=%s",
            source, name, len(matches), len(deliveries),
        )
    return imported


def list_datasets() -> list[dict[str, Any]]:
    return db.list_datasets()


def latest_dataset_id() -> str | None:
    datasets = db.list_datasets()
    return datasets[0]["dataset_id"] if datasets else None


def resolve_dataset_scope(scope: str | None = "all", question: str = "") -> str:
    """Resolve explicit historical references; otherwise default to every import."""
    datasets = db.list_datasets()
    if not datasets:
        return "all"

    text = question.lower()
    if "previous dataset" in text or "previous import" in text or "earlier dataset" in text:
        return datasets[1]["dataset_id"] if len(datasets) >= 2 else "__no_previous_dataset__"
    if "latest dataset" in text or "current dataset" in text or "latest import" in text:
        return datasets[0]["dataset_id"]

    # 'latest' is retained as an explicit compatibility alias for callers that
    # deliberately request the most recent import. It is never the default.
    if scope == "latest":
        return datasets[0]["dataset_id"]
    if scope in (None, "", "all"):
        return "all"
    if any(item["dataset_id"] == scope for item in datasets):
        return scope
    raise ValueError(f"Unknown dataset scope: {scope}")



def team_catalog(competition: str | None = None, dataset_scope: str = "all") -> list[str]:
    """Return distinct source team labels from the live imported match catalogue.

    Competition discovery and team discovery are data-driven. No tournament names
    or team rosters are embedded in application code. When a competition is supplied,
    labels are restricted to that competition before entity resolution.
    """
    if not settings.cricket_db.exists():
        return []
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        existing = {row[0].lower() for row in con.execute("SHOW TABLES").fetchall()}
        if "matches_all" not in existing:
            return []
        predicates: list[str] = []
        params: list[Any] = []
        if dataset_scope != "all":
            predicates.append("dataset_id = ?")
            params.append(dataset_scope)
        if competition:
            predicates.append("LOWER(TRIM(CAST(competition AS VARCHAR))) = LOWER(?)")
            params.append(competition.strip())
        where = " WHERE " + " AND ".join(predicates) if predicates else ""
        rows = con.execute(
            f"""SELECT DISTINCT team FROM (
                    SELECT team1 AS team, dataset_id, competition FROM matches_all{where}
                    UNION ALL
                    SELECT team2 AS team, dataset_id, competition FROM matches_all{where}
                ) AS source_teams
                WHERE team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> ''
                ORDER BY team""",
            params + params,
        ).fetchall()
        return [str(row[0]).strip() for row in rows if row and row[0] is not None]
    finally:
        con.close()


def competition_catalog_like(terms: list[str], dataset_scope: str = "all") -> list[str]:
    """Find imported competition labels with prepared SQL ILIKE predicates."""
    terms = [str(term).strip() for term in terms if str(term).strip()]
    if not terms or not settings.cricket_db.exists():
        return []
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        tables = {str(row[0]).casefold() for row in con.execute("SHOW TABLES").fetchall()}
        if "matches_all" not in tables:
            return []
        predicates = ["competition ILIKE ?" for _ in terms]
        params: list[Any] = []
        for term in terms:
            escaped_term = term.replace("%", "\\%").replace("_", "\\_")
            params.append(f"%{escaped_term}%")
        scope_clause = ""
        if dataset_scope != "all":
            scope_clause = " AND dataset_id = ?"
            params.append(dataset_scope)
        rows = con.execute(
            "SELECT DISTINCT competition FROM matches_all WHERE competition IS NOT NULL AND ("
            + " OR ".join(predicates) + ")" + scope_clause + " ORDER BY competition",
            params,
        ).fetchall()
        return [str(row[0]).strip() for row in rows if row and row[0] and str(row[0]).strip()]
    finally:
        con.close()


def player_catalog(limit: int = 200, dataset_scope: str = "all") -> list[dict[str, Any]]:
    """Return a data-derived inventory of recently active players.

    This is an entity-resolution catalogue only. It intentionally stores no
    calculated career statistics or team affiliations in the alias resource.
    """
    if not settings.cricket_db.exists():
        return []
    limit = max(1, min(int(limit), 200))
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        existing = {row[0].lower() for row in con.execute("SHOW TABLES").fetchall()}
        if "deliveries_all" not in existing:
            return []
        predicate = "WHERE dataset_id = ? AND" if dataset_scope != "all" else "WHERE"
        params: list[Any] = [dataset_scope] if dataset_scope != "all" else []
        query = f"""
            WITH appearances AS (
                SELECT batter AS player, match_id, dataset_id, match_date
                FROM deliveries_all {predicate} batter IS NOT NULL
                UNION ALL
                SELECT bowler AS player, match_id, dataset_id, match_date
                FROM deliveries_all {predicate} bowler IS NOT NULL
            )
            SELECT player,
                   COUNT(DISTINCT CAST(dataset_id AS VARCHAR) || ':' || CAST(match_id AS VARCHAR)) AS distinct_matches,
                   MAX(CAST(match_date AS VARCHAR)) AS last_seen
            FROM appearances
            WHERE player IS NOT NULL AND TRIM(CAST(player AS VARCHAR)) <> ''
            GROUP BY player
            ORDER BY last_seen DESC NULLS LAST, distinct_matches DESC, player ASC
            LIMIT {limit}
        """
        # The dataset predicate occurs in both UNION branches.
        query_params = params + params
        rows = con.execute(query, query_params).fetchall()
        return [
            {"player": row[0], "distinct_matches": int(row[1] or 0), "last_seen": row[2]}
            for row in rows
        ]
    finally:
        con.close()


def table_counts(dataset_scope: str = "all") -> list[dict[str, Any]]:
    if not settings.cricket_db.exists():
        return []
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        existing_tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if not {"matches_all", "deliveries_all"}.issubset(existing_tables):
            return []
        rows: list[dict[str, Any]] = []
        for table in ("matches_all", "deliveries_all"):
            if dataset_scope == "all":
                count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            else:
                count = con.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE dataset_id=?", [dataset_scope]
                ).fetchone()[0]
            rows.append({"table_name": table.removesuffix("_all"), "row_count": int(count)})
        return rows
    finally:
        con.close()


def delete_dataset(dataset_id: str) -> dict[str, Any]:
    """Delete one imported dataset and its dataset-scoped documents from every store.

    The operation is idempotent at the storage layers. Global Cricket documents and
    conversation transcripts are retained. There is currently no separate graph DB;
    Qdrant + SQLite are the active knowledge index and catalogue.
    """
    record = db.get_dataset(dataset_id)
    if record is None:
        raise KeyError(f"Dataset not found: {dataset_id}")

    from backend.services import ingestion
    from backend.services.vector_store import delete_dataset_scope

    scoped_documents = db.list_documents_for_scope(dataset_id)
    # Remove vectors first. If Qdrant is unavailable, retain the registry/files so the
    # user can retry rather than leaving a half-deleted document catalogue.
    for document in scoped_documents:
        ingestion.delete_document(document["document_id"])

    # Catch orphan Qdrant points created by an interrupted ingestion.
    delete_dataset_scope(dataset_id)

    if settings.cricket_db.exists():
        con = duckdb.connect(
            str(settings.cricket_db),
            config={
                "enable_external_access": "false",
                "memory_limit": settings.duckdb_memory_limit,
                "threads": str(settings.duckdb_threads),
            },
        )
        try:
            con.begin()
            tables = {row[0].lower() for row in con.execute("SHOW TABLES").fetchall()}
            if "matches_all" in tables:
                con.execute("DELETE FROM matches_all WHERE dataset_id = ?", [dataset_id])
            if "deliveries_all" in tables:
                con.execute("DELETE FROM deliveries_all WHERE dataset_id = ?", [dataset_id])
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # Registry deletion happens after the physical/index stores have been cleaned.
    db.delete_dataset_record(dataset_id)
    try:
        from backend.entities.catalog import refresh_player_catalog
        refresh_player_catalog(limit=200)
    except Exception:
        logger.exception("PLAYER_CATALOG_REFRESH_FAILED_AFTER_DELETE dataset_id=%s", dataset_id)

    source_path = record.get("source_path")
    if source_path and record.get("source_type") == "cricsheet_zip":
        archive_root = (settings.data_dir / "cricket" / "dataset_archives").resolve()
        candidate = Path(source_path).resolve()
        if candidate.is_relative_to(archive_root):
            candidate.unlink(missing_ok=True)

    logger.info(
        "DATASET_DELETED dataset_id=%s name=%s matches=%s deliveries=%s scoped_documents=%s",
        dataset_id, record.get("dataset_name"), record.get("matches_count"),
        record.get("deliveries_count"), len(scoped_documents),
    )
    return {
        "dataset_id": dataset_id,
        "dataset_name": record.get("dataset_name"),
        "matches_deleted": int(record.get("matches_count") or 0),
        "deliveries_deleted": int(record.get("deliveries_count") or 0),
        "documents_deleted": len(scoped_documents),
    }


def schema_context(dataset_scope: str = "all") -> str:
    if not settings.cricket_db.exists():
        return "No cricket datasets have been imported."
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        existing_tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if not {"matches_all", "deliveries_all"}.issubset(existing_tables):
            return "No cricket match tables have been imported."
        blocks = []
        for table in ("matches_all", "deliveries_all"):
            columns = con.execute(f"DESCRIBE {table}").fetchall()
            names = ", ".join(f"{row[0]} ({row[1]})" for row in columns)
            if dataset_scope == "all":
                values = con.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]
            else:
                values = con.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE dataset_id=?", [dataset_scope]
                ).fetchone()[0]
            blocks.append(f"{table.removesuffix('_all')} rows={values}; columns={names}")
        datasets = db.list_datasets()
        comps: set[str] = set()
        for dataset in datasets:
            if dataset_scope == "all" or dataset["dataset_id"] == dataset_scope:
                comps.update(dataset.get("competitions", []))
        blocks.append("Competition values actually present: " + ", ".join(sorted(comps)))
        try:
            if dataset_scope == "all":
                teams = con.execute(
                    """SELECT DISTINCT team FROM (
                           SELECT team1 AS team FROM matches_all
                           UNION ALL SELECT team2 AS team FROM matches_all
                           UNION ALL SELECT winner AS team FROM matches_all
                       ) WHERE team IS NOT NULL ORDER BY team LIMIT 80"""
                ).fetchall()
            else:
                teams = con.execute(
                    """SELECT DISTINCT team FROM (
                           SELECT team1 AS team FROM matches_all WHERE dataset_id=?
                           UNION ALL SELECT team2 AS team FROM matches_all WHERE dataset_id=?
                           UNION ALL SELECT winner AS team FROM matches_all WHERE dataset_id=?
                       ) WHERE team IS NOT NULL ORDER BY team LIMIT 80""",
                    [dataset_scope, dataset_scope, dataset_scope],
                ).fetchall()
            blocks.append("Team names actually present: " + ", ".join(row[0] for row in teams))
        except Exception:
            logger.debug("Could not profile team names for schema context", exc_info=True)
        blocks.append("Dataset registry: " + json.dumps([
            {"dataset_id": d["dataset_id"], "dataset_name": d["dataset_name"],
             "matches": d["matches_count"], "deliveries": d["deliveries_count"],
             "competitions": d["competitions"], "seasons": d["seasons"]}
            for d in datasets
        ], default=str))
        return "\n".join(blocks)
    finally:
        con.close()


def allowed_table_names() -> set[str]:
    names = {"matches", "deliveries"}
    names.update(item["table_name"].lower() for item in db.list_tables("cricket"))
    return names


def execute_query(sql: str, dataset_scope: str = "all") -> tuple[list[dict[str, Any]], float]:
    """Execute one validated read-only query against a temporary dataset-scoped view."""
    import threading
    import time
    from datetime import date
    from decimal import Decimal

    if dataset_scope == "__no_previous_dataset__":
        raise ValueError("There is no earlier imported dataset in the dataset history.")
    if not settings.cricket_db.exists():
        raise FileNotFoundError("No versioned Cricket DuckDB catalog exists yet.")

    con = duckdb.connect(
        str(settings.cricket_db),
        config={
            "enable_external_access": "false",
            "memory_limit": settings.duckdb_memory_limit,
            "threads": str(settings.duckdb_threads),
        },
    )
    timer: threading.Timer | None = None
    started = time.perf_counter()
    try:
        existing_tables = {row[0].lower() for row in con.execute("SHOW TABLES").fetchall()}
        scope_literal = "'" + dataset_scope.replace("'", "''") + "'"
        if "matches_all" in existing_tables:
            if dataset_scope == "all":
                con.execute("CREATE OR REPLACE TEMP VIEW matches AS SELECT * FROM matches_all")
            else:
                con.execute(
                    "CREATE OR REPLACE TEMP VIEW matches AS "
                    f"SELECT * FROM matches_all WHERE dataset_id={scope_literal}"
                )
        if "deliveries_all" in existing_tables:
            if dataset_scope == "all":
                con.execute("CREATE OR REPLACE TEMP VIEW deliveries AS SELECT * FROM deliveries_all")
            else:
                con.execute(
                    "CREATE OR REPLACE TEMP VIEW deliveries AS "
                    f"SELECT * FROM deliveries_all WHERE dataset_id={scope_literal}"
                )

        def safe_value(value: Any) -> Any:
            if isinstance(value, (date, datetime)):
                return value.isoformat()
            if isinstance(value, Decimal):
                return float(value)
            if hasattr(value, "item"):
                try:
                    return value.item()
                except Exception:
                    pass
            return value

        timer = threading.Timer(settings.sql_timeout_seconds, con.interrupt)
        timer.daemon = True
        timer.start()
        cursor = con.execute(sql)
        columns = [item[0] for item in (cursor.description or [])]
        raw_rows = cursor.fetchmany(settings.sql_max_rows)
        rows = [
            {name: safe_value(value) for name, value in zip(columns, row)}
            for row in raw_rows
        ]
        return rows, round(time.perf_counter() - started, 3)
    finally:
        if timer is not None:
            timer.cancel()
        con.close()
