import json
import logging
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from backend.config import settings
from backend.cricket_formats import infer_document_format

logger = logging.getLogger("cricket.metadata")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    settings.ensure_dirs()
    connection = sqlite3.connect(
        settings.metadata_db,
        timeout=30,
        check_same_thread=False,
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _ensure_column(connection: sqlite3.Connection, table: str, column: str, ddl: str) -> bool:
    existing = {
        row[1]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in existing:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        return True
    return False


def init_db() -> None:
    """Create/upgrade metadata tables without deleting existing chats or documents."""
    with connect() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                workspace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL DEFAULT 'cricket',
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                sha256 TEXT,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                page_count INTEGER NOT NULL DEFAULT 0,
                dataset_scope TEXT NOT NULL DEFAULT 'all',
                format_scope TEXT NOT NULL DEFAULT 'ALL_FORMATS'
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                page_number INTEGER,
                content TEXT NOT NULL,
                section TEXT,
                dataset_scope TEXT NOT NULL DEFAULT 'all',
                format_scope TEXT NOT NULL DEFAULT 'ALL_FORMATS'
            );
            CREATE TABLE IF NOT EXISTS tables_catalog (
                workspace_id TEXT NOT NULL,
                table_name TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                row_count INTEGER,
                schema_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                document_id TEXT,
                PRIMARY KEY (workspace_id, table_name)
            );
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                dataset_name TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                source_sha256 TEXT,
                source_type TEXT NOT NULL DEFAULT 'cricsheet_zip',
                imported_at TEXT NOT NULL,
                matches_count INTEGER NOT NULL DEFAULT 0,
                deliveries_count INTEGER NOT NULL DEFAULT 0,
                competitions_json TEXT NOT NULL DEFAULT '[]',
                seasons_json TEXT NOT NULL DEFAULT '[]',
                start_date TEXT,
                end_date TEXT,
                status TEXT NOT NULL DEFAULT 'ready',
                notes TEXT DEFAULT '',
                source_path TEXT,
                match_fingerprint TEXT,
                source_url TEXT,
                source_license TEXT,
                retrieved_at TEXT,
                ingestion_version TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_datasets_imported
                ON datasets(imported_at DESC);
            CREATE TABLE IF NOT EXISTS dataset_tombstones (
                source_sha256 TEXT,
                match_fingerprint TEXT,
                dataset_name TEXT,
                deleted_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_meta (
                meta_key TEXT PRIMARY KEY,
                meta_value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL DEFAULT 'cricket',
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                mode TEXT,
                route TEXT,
                sql TEXT,
                rows_json TEXT,
                sources_json TEXT,
                tasks_json TEXT,
                warnings_json TEXT,
                query_plan_json TEXT,
                provenance_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON chat_messages(conversation_id, created_at);
            """
        )
        _ensure_column(con, "documents", "sha256", "TEXT")
        _ensure_column(con, "documents", "chunk_count", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(con, "documents", "page_count", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(con, "documents", "dataset_scope", "TEXT NOT NULL DEFAULT 'all'")
        documents_format_added = _ensure_column(
            con, "documents", "format_scope", "TEXT NOT NULL DEFAULT 'ALL_FORMATS'"
        )
        _ensure_column(con, "chunks", "section", "TEXT")
        _ensure_column(con, "chunks", "dataset_scope", "TEXT NOT NULL DEFAULT 'all'")
        _ensure_column(con, "chunks", "format_scope", "TEXT NOT NULL DEFAULT 'ALL_FORMATS'")
        # One-time filename-based migration for existing documents whose format
        # was previously left at ALL_FORMATS. This is essential for V1.2.3 users:
        # the column already existed there, so a simple ADD COLUMN migration would
        # not classify their existing T20/ODI rulebooks. New uploads use AUTO or an
        # explicit format selector and are not touched by this migration later.
        migration_key = "infer_legacy_document_format_scope_v1"
        migration_done = con.execute(
            "SELECT 1 FROM app_meta WHERE meta_key=?", (migration_key,)
        ).fetchone()
        if not migration_done:
            legacy_docs = con.execute(
                "SELECT document_id, filename, format_scope FROM documents"
            ).fetchall()
            migrated_count = 0
            for item in legacy_docs:
                current_scope = (item["format_scope"] or "ALL_FORMATS").upper()
                inferred_scope = infer_document_format(item["filename"])
                if current_scope in {"", "ALL_FORMATS"} and inferred_scope != "ALL_FORMATS":
                    con.execute(
                        "UPDATE documents SET format_scope=? WHERE document_id=?",
                        (inferred_scope, item["document_id"]),
                    )
                    con.execute(
                        "UPDATE chunks SET format_scope=? WHERE document_id=?",
                        (inferred_scope, item["document_id"]),
                    )
                    migrated_count += 1
            con.execute(
                "INSERT INTO app_meta(meta_key, meta_value) VALUES (?, ?)",
                (migration_key, now_iso()),
            )
            logger.info(
                "DOCUMENT_FORMAT_SCOPE_MIGRATION completed migrated_documents=%s",
                migrated_count,
            )
        _ensure_column(con, "chat_messages", "mode", "TEXT")
        _ensure_column(con, "chat_messages", "route", "TEXT")
        _ensure_column(con, "chat_messages", "sql", "TEXT")
        _ensure_column(con, "chat_messages", "rows_json", "TEXT")
        _ensure_column(con, "chat_messages", "sources_json", "TEXT")
        _ensure_column(con, "chat_messages", "tasks_json", "TEXT")
        _ensure_column(con, "chat_messages", "warnings_json", "TEXT")
        _ensure_column(con, "chat_messages", "query_plan_json", "TEXT")
        _ensure_column(con, "chat_messages", "provenance_json", "TEXT")
        _ensure_column(con, "chat_messages", "created_at", "TEXT")
        _ensure_column(con, "tables_catalog", "document_id", "TEXT")
        _ensure_column(con, "datasets", "source_path", "TEXT")
        _ensure_column(con, "datasets", "match_fingerprint", "TEXT")
        _ensure_column(con, "datasets", "source_url", "TEXT")
        _ensure_column(con, "datasets", "source_license", "TEXT")
        _ensure_column(con, "datasets", "retrieved_at", "TEXT")
        _ensure_column(con, "datasets", "ingestion_version", "TEXT")

        try:
            con.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED, workspace_id UNINDEXED,
                    document_id UNINDEXED, filename UNINDEXED,
                    page_number UNINDEXED, content, tokenize='unicode61'
                )"""
            )
        except sqlite3.OperationalError as exc:
            raise RuntimeError("SQLite FTS5 is unavailable in this Python build.") from exc

        # Backfill the lexical index when upgrading a database that already has chunks.
        con.execute(
            """INSERT INTO chunks_fts
               (chunk_id, workspace_id, document_id, filename, page_number, content)
               SELECT c.chunk_id, c.workspace_id, c.document_id, c.filename,
                      COALESCE(CAST(c.page_number AS TEXT), ''), c.content
               FROM chunks AS c
               WHERE NOT EXISTS (
                   SELECT 1 FROM chunks_fts AS f WHERE f.chunk_id=c.chunk_id
               )"""
        )

        con.execute(
            "INSERT OR IGNORE INTO workspaces VALUES (?, ?, ?, ?)",
            ("cricket", "Cricket", "Cricket datasets and documents", now_iso()),
        )


def workspace_exists(workspace_id: str) -> bool:
    return workspace_id == "cricket"


def add_document(
    document_id: str,
    workspace_id: str,
    filename: str,
    path: str,
    kind: str,
    status: str,
    sha256: str | None = None,
    dataset_scope: str = "all",
    format_scope: str = "ALL_FORMATS",
) -> None:
    with connect() as con:
        con.execute(
            """INSERT INTO documents
               (document_id, workspace_id, filename, stored_path, kind, status,
                created_at, sha256, chunk_count, page_count, dataset_scope, format_scope)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)""",
            (document_id, workspace_id, filename, path, kind, status, now_iso(), sha256,
             dataset_scope, format_scope),
        )



def get_document(document_id: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
    return dict(row) if row else None


def find_document_by_filename(filename: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute(
            "SELECT * FROM documents WHERE filename=? ORDER BY created_at DESC LIMIT 1",
            (filename,),
        ).fetchone()
    return dict(row) if row else None


def update_document_hash(document_id: str, sha256: str) -> None:
    with connect() as con:
        con.execute("UPDATE documents SET sha256=? WHERE document_id=?", (sha256, document_id))


def get_document_by_hash(
    sha256: str,
    dataset_scope: str | None = None,
    format_scope: str | None = None,
) -> dict[str, Any] | None:
    with connect() as con:
        if dataset_scope is None:
            row = con.execute(
                "SELECT * FROM documents WHERE sha256=? AND status='ready' ORDER BY created_at DESC LIMIT 1",
                (sha256,),
            ).fetchone()
        elif format_scope is None:
            row = con.execute(
                "SELECT * FROM documents WHERE sha256=? AND dataset_scope=? AND status='ready' ORDER BY created_at DESC LIMIT 1",
                (sha256, dataset_scope),
            ).fetchone()
        else:
            row = con.execute(
                "SELECT * FROM documents WHERE sha256=? AND dataset_scope=? AND format_scope=? AND status='ready' ORDER BY created_at DESC LIMIT 1",
                (sha256, dataset_scope, format_scope),
            ).fetchone()
    return dict(row) if row else None


def update_document_status(
    document_id: str,
    status: str,
    *,
    chunk_count: int | None = None,
    page_count: int | None = None,
) -> None:
    fields = ["status=?"]
    values: list[Any] = [status]
    if chunk_count is not None:
        fields.append("chunk_count=?")
        values.append(chunk_count)
    if page_count is not None:
        fields.append("page_count=?")
        values.append(page_count)
    values.append(document_id)
    with connect() as con:
        con.execute(
            f"UPDATE documents SET {', '.join(fields)} WHERE document_id=?",
            values,
        )


def delete_document_record(document_id: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM documents WHERE document_id=?", (document_id,))


def list_documents(workspace_id: str = "cricket") -> list[dict[str, Any]]:
    with connect() as con:
        rows = con.execute(
            """SELECT document_id, filename, kind, status, created_at,
                      stored_path, sha256, chunk_count, page_count, dataset_scope, format_scope
               FROM documents WHERE workspace_id=? ORDER BY created_at DESC""",
            (workspace_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def list_retrieval_documents(
    workspace_id: str = "cricket",
    dataset_scope: str = "all",
    format_scope: str | None = None,
) -> list[dict[str, Any]]:
    """Return ready document records eligible for a retrieval request.

    Dataset 'all' means every imported dataset plus global documents. A specific
    dataset includes global documents and documents assigned to that dataset.
    A specific cricket format includes ALL_FORMATS documents and that format only.
    """
    clauses = ["workspace_id=?", "kind='document'", "status='ready'"]
    params: list[Any] = [workspace_id]
    if dataset_scope not in (None, "", "all"):
        clauses.append("(dataset_scope='all' OR dataset_scope=? OR dataset_scope IS NULL OR dataset_scope='')")
        params.append(dataset_scope)
    if format_scope and format_scope.upper() not in {"ALL", "ALL_FORMATS"}:
        clauses.append("(format_scope='ALL_FORMATS' OR format_scope=? OR format_scope IS NULL OR format_scope='')")
        params.append(format_scope.upper())
    query = (
        "SELECT document_id, filename, dataset_scope, format_scope, chunk_count, page_count "
        "FROM documents WHERE " + " AND ".join(clauses) + " ORDER BY created_at DESC"
    )
    with connect() as con:
        rows = con.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def list_documents_for_scope(dataset_scope: str) -> list[dict[str, Any]]:
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM documents WHERE workspace_id='cricket' AND dataset_scope=? ORDER BY created_at",
            (dataset_scope,),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_document_metadata(document_id: str) -> dict[str, Any] | None:
    """Delete a document's SQLite records, FTS rows and stored citation payloads."""
    with connect() as con:
        row = con.execute(
            "SELECT * FROM documents WHERE document_id=? AND workspace_id='cricket'",
            (document_id,),
        ).fetchone()
        if row is None:
            return None
        document = dict(row)
        chunk_ids = [item[0] for item in con.execute(
            "SELECT chunk_id FROM chunks WHERE document_id=?", (document_id,)
        ).fetchall()]
        for chunk_id in chunk_ids:
            con.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
        con.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
        con.execute("DELETE FROM tables_catalog WHERE document_id=?", (document_id,))
        # Remove persisted source excerpts for this document while retaining chat text/history.
        message_rows = con.execute(
            "SELECT message_id, sources_json FROM chat_messages WHERE sources_json IS NOT NULL"
        ).fetchall()
        for message in message_rows:
            try:
                sources = json.loads(message["sources_json"] or "[]")
            except (TypeError, ValueError):
                continue
            filtered = [
                source for source in sources
                if not isinstance(source, dict) or source.get("document_id") != document_id
            ]
            if len(filtered) != len(sources):
                con.execute(
                    "UPDATE chat_messages SET sources_json=? WHERE message_id=?",
                    (json.dumps(filtered, ensure_ascii=False, default=str), message["message_id"]),
                )
        con.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
    return document


def delete_documents_for_scope(dataset_scope: str) -> list[dict[str, Any]]:
    """Delete metadata/chunks/FTS for all documents tied to one dataset scope."""
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM documents WHERE workspace_id='cricket' AND dataset_scope=?",
            (dataset_scope,),
        ).fetchall()
        documents = [dict(row) for row in rows]
        for document in documents:
            document_id = document["document_id"]
            chunk_ids = [item[0] for item in con.execute(
                "SELECT chunk_id FROM chunks WHERE document_id=?", (document_id,)
            ).fetchall()]
            for chunk_id in chunk_ids:
                con.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
            con.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            con.execute("DELETE FROM tables_catalog WHERE document_id=?", (document_id,))
            con.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
            message_rows = con.execute(
                "SELECT message_id, sources_json FROM chat_messages WHERE sources_json IS NOT NULL"
            ).fetchall()
            for message in message_rows:
                try:
                    sources = json.loads(message["sources_json"] or "[]")
                except (TypeError, ValueError):
                    continue
                filtered = [
                    source for source in sources
                    if not isinstance(source, dict) or source.get("document_id") != document_id
                ]
                if len(filtered) != len(sources):
                    con.execute(
                        "UPDATE chat_messages SET sources_json=? WHERE message_id=?",
                        (json.dumps(filtered, ensure_ascii=False, default=str), message["message_id"]),
                    )
    return documents


def add_chunks(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with connect() as con:
        for row in rows:
            con.execute(
                """INSERT OR REPLACE INTO chunks
                   (chunk_id, workspace_id, document_id, filename, page_number, content, section, dataset_scope, format_scope)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    row["chunk_id"], row["workspace_id"], row["document_id"],
                    row["filename"], row.get("page_number"), row["content"],
                    row.get("section"), row.get("dataset_scope", "all"),
                    row.get("format_scope", "ALL_FORMATS"),
                ),
            )
            con.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (row["chunk_id"],))
            con.execute(
                """INSERT INTO chunks_fts
                   (chunk_id, workspace_id, document_id, filename, page_number, content)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    row["chunk_id"], row["workspace_id"], row["document_id"],
                    row["filename"], str(row.get("page_number") or ""), row["content"],
                ),
            )


def delete_document_chunks(document_id: str) -> None:
    with connect() as con:
        ids = [r[0] for r in con.execute(
            "SELECT chunk_id FROM chunks WHERE document_id=?", (document_id,)
        ).fetchall()]
        for chunk_id in ids:
            con.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
        con.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))


def keyword_search(
    workspace_id: str,
    query: str,
    limit: int = 10,
    dataset_scope: str = "all",
    format_scope: str | None = None,
) -> list[dict[str, Any]]:
    tokens = re.findall(r"[A-Za-z0-9_]+", query.lower())
    if not tokens:
        return []
    stop = {"what", "are", "the", "a", "an", "of", "is", "to", "and", "in", "on", "for", "explain", "regarding", "between", "when", "does", "do"}
    key_tokens = [token for token in tokens if token not in stop][:8]
    if not key_tokens:
        key_tokens = tokens[:8]
    # Use the informative terms together first; OR is only a broad fallback.
    expressions = [
        " AND ".join(f'"{token}"' for token in key_tokens),
        " OR ".join(f'"{token}"' for token in key_tokens),
    ]
    for expression in expressions:
        try:
            with connect() as con:
                rows = con.execute(
                    """SELECT chunks_fts.chunk_id, chunks_fts.document_id,
                              chunks_fts.filename, chunks_fts.page_number, chunks_fts.content,
                              c.section, c.format_scope, c.dataset_scope,
                              bm25(chunks_fts) AS score
                       FROM chunks_fts
                       JOIN chunks AS c ON c.chunk_id=chunks_fts.chunk_id
                       WHERE chunks_fts MATCH ? AND chunks_fts.workspace_id=?
                         AND (?='all' OR c.dataset_scope='all' OR c.dataset_scope=? OR c.dataset_scope IS NULL OR c.dataset_scope='')
                         AND (? IS NULL OR ?='ALL_FORMATS' OR c.format_scope='ALL_FORMATS' OR c.format_scope=? OR c.format_scope IS NULL OR c.format_scope='')
                       ORDER BY score LIMIT ?""",
                    (expression, workspace_id, dataset_scope, dataset_scope,
                     format_scope, format_scope, format_scope, limit),
                ).fetchall()
            if rows:
                return [dict(row) for row in rows]
        except sqlite3.OperationalError:
            continue
    return []


def register_table(
    workspace_id: str,
    table_name: str,
    source_filename: str,
    row_count: int,
    schema: dict[str, Any],
    document_id: str | None = None,
) -> None:
    with connect() as con:
        con.execute(
            """INSERT OR REPLACE INTO tables_catalog
               (workspace_id, table_name, source_filename, row_count, schema_json, created_at, document_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (workspace_id, table_name, source_filename, row_count,
             json.dumps(schema, default=str), now_iso(), document_id),
        )


def list_tables_for_document(document_id: str) -> list[dict[str, Any]]:
    prefix = f"upload_{document_id.replace('-', '')[:8]}_%"
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM tables_catalog WHERE document_id=? OR table_name LIKE ?",
            (document_id, prefix),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_table_records_for_document(document_id: str) -> None:
    prefix = f"upload_{document_id.replace('-', '')[:8]}_%"
    with connect() as con:
        con.execute(
            "DELETE FROM tables_catalog WHERE document_id=? OR table_name LIKE ?",
            (document_id, prefix),
        )


def list_tables(workspace_id: str = "cricket") -> list[dict[str, Any]]:
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM tables_catalog WHERE workspace_id=? ORDER BY table_name",
            (workspace_id,),
        ).fetchall()
    return [
        {**dict(row), "schema": json.loads(row["schema_json"])}
        for row in rows
    ]


def add_dataset(record: dict[str, Any]) -> None:
    with connect() as con:
        con.execute(
            """INSERT INTO datasets (
                dataset_id, dataset_name, source_filename, source_sha256, source_type,
                imported_at, matches_count, deliveries_count, competitions_json,
                seasons_json, start_date, end_date, status, notes, source_path, match_fingerprint,
                source_url, source_license, retrieved_at, ingestion_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["dataset_id"], record["dataset_name"], record["source_filename"],
                record.get("source_sha256"), record.get("source_type", "cricsheet_zip"),
                record.get("imported_at", now_iso()), record.get("matches_count", 0),
                record.get("deliveries_count", 0),
                json.dumps(record.get("competitions", []), default=str),
                json.dumps(record.get("seasons", []), default=str),
                record.get("start_date"), record.get("end_date"),
                record.get("status", "ready"), record.get("notes", ""),
                record.get("source_path"), record.get("match_fingerprint"),
                record.get("source_url"), record.get("source_license"),
                record.get("retrieved_at"), record.get("ingestion_version"),
            ),
        )


def dataset_by_fingerprint(fingerprint: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute(
            "SELECT * FROM datasets WHERE match_fingerprint=? AND status='ready' LIMIT 1",
            (fingerprint,),
        ).fetchone()
    return _dataset_dict(row) if row else None


def dataset_by_hash(sha256: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute(
            "SELECT * FROM datasets WHERE source_sha256=? AND status='ready' LIMIT 1",
            (sha256,),
        ).fetchone()
    return _dataset_dict(row) if row else None


def _dataset_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["competitions"] = json.loads(result.pop("competitions_json") or "[]")
    result["seasons"] = json.loads(result.pop("seasons_json") or "[]")
    return result


def list_datasets() -> list[dict[str, Any]]:
    with connect() as con:
        rows = con.execute("SELECT * FROM datasets ORDER BY imported_at DESC").fetchall()
    return [_dataset_dict(row) for row in rows]


def get_dataset(dataset_id: str) -> dict[str, Any] | None:
    with connect() as con:
        row = con.execute("SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
    return _dataset_dict(row) if row else None


def delete_dataset_record(dataset_id: str) -> None:
    with connect() as con:
        row = con.execute("SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
        if row is None:
            return
        record = dict(row)
        # Legacy snapshots are auto-discovered at startup. Keep a tombstone so a
        # deliberately deleted legacy import is not silently resurrected next time.
        if record.get("source_type") == "legacy_catalog_snapshot":
            con.execute(
                """INSERT INTO dataset_tombstones
                   (source_sha256, match_fingerprint, dataset_name, deleted_at)
                   VALUES (?, ?, ?, ?)""",
                (record.get("source_sha256"), record.get("match_fingerprint"),
                 record.get("dataset_name"), now_iso()),
            )
        con.execute("DELETE FROM datasets WHERE dataset_id=?", (dataset_id,))


def is_legacy_dataset_tombstoned(source_sha256: str, match_fingerprint: str) -> bool:
    with connect() as con:
        row = con.execute(
            """SELECT 1 FROM dataset_tombstones
               WHERE source_sha256=? OR match_fingerprint=? LIMIT 1""",
            (source_sha256, match_fingerprint),
        ).fetchone()
    return row is not None


def create_conversation(title: str = "New chat") -> dict[str, Any]:
    conversation_id = str(uuid.uuid4())
    timestamp = now_iso()
    with connect() as con:
        con.execute(
            "INSERT INTO conversations VALUES (?, 'cricket', ?, ?, ?)",
            (conversation_id, (title.strip() or "New chat")[:100], timestamp, timestamp),
        )
    return get_conversation(conversation_id) or {}


def list_conversations() -> list[dict[str, Any]]:
    with connect() as con:
        rows = con.execute(
            """SELECT conversation_id, title, created_at, updated_at
               FROM conversations WHERE workspace_id='cricket'
               ORDER BY updated_at DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    with connect() as con:
        conversation = con.execute(
            "SELECT * FROM conversations WHERE conversation_id=? AND workspace_id='cricket'",
            (conversation_id,),
        ).fetchone()
        if conversation is None:
            return None
        messages = con.execute(
            "SELECT * FROM chat_messages WHERE conversation_id=? ORDER BY created_at, rowid",
            (conversation_id,),
        ).fetchall()
    result = dict(conversation)
    result["messages"] = []
    json_columns = (
        "rows_json", "sources_json", "tasks_json", "warnings_json", "query_plan_json",
        "provenance_json",
    )
    for message in messages:
        item = dict(message)
        for column in json_columns:
            value = item.pop(column, None)
            fallback = "null" if column in {"query_plan_json", "provenance_json"} else "[]"
            item[column.removesuffix("_json")] = json.loads(value or fallback)
        result["messages"].append(item)
    return result


def append_message(
    conversation_id: str,
    role: str,
    content: str,
    mode: str | None = None,
    route: str | None = None,
    sql: str | None = None,
    rows: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    tasks: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    query_plan: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> str:
    message_id = str(uuid.uuid4())
    timestamp = now_iso()
    with connect() as con:
        con.execute(
            """INSERT INTO chat_messages (
                message_id, conversation_id, role, content, mode, route, sql,
                rows_json, sources_json, tasks_json, warnings_json, query_plan_json, provenance_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                message_id, conversation_id, role, content, mode, route, sql,
                json.dumps(rows or [], default=str), json.dumps(sources or [], default=str),
                json.dumps(tasks or [], default=str), json.dumps(warnings or [], default=str),
                json.dumps(query_plan, default=str) if query_plan else None,
                json.dumps(provenance, default=str) if provenance else None,
                timestamp,
            ),
        )
        con.execute(
            "UPDATE conversations SET updated_at=? WHERE conversation_id=?",
            (timestamp, conversation_id),
        )
        if role == "user":
            row = con.execute(
                "SELECT title FROM conversations WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()
            if row and row["title"] == "New chat":
                con.execute(
                    "UPDATE conversations SET title=? WHERE conversation_id=?",
                    (content.strip()[:72] or "New chat", conversation_id),
                )
    return message_id


def delete_conversation(conversation_id: str) -> None:
    with connect() as con:
        con.execute(
            "DELETE FROM conversations WHERE conversation_id=? AND workspace_id='cricket'",
            (conversation_id,),
        )
