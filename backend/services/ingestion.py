import hashlib
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import models

from backend import db
from backend.cricket_formats import normalize_format_scope
from backend.config import settings
from backend.services import documents, tabular
from backend.services.chunking import chunk_items
from backend.services.llm import embed
from backend.services.vector_store import delete_document as delete_document_vectors, upsert

logger = logging.getLogger("cricket.ingestion")
TABULAR_EXTENSIONS = {
    ".csv", ".tsv", ".xlsx", ".xlsm", ".json", ".jsonl", ".ndjson", ".parquet"
}
DOCUMENT_EXTENSIONS = documents.SUPPORTED_DOCUMENTS
ALLOWED_EXTENSIONS = TABULAR_EXTENSIONS | DOCUMENT_EXTENSIONS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_file(
    source_path: Path,
    workspace_id: str,
    original_filename: str,
    *,
    force_reindex: bool = False,
    dataset_scope: str = "all",
    format_scope: str = "AUTO",
) -> dict[str, Any]:
    if workspace_id != "cricket":
        raise ValueError("Only the Cricket knowledge base is enabled.")
    ext = source_path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

    if dataset_scope != "all" and db.get_dataset(dataset_scope) is None:
        raise ValueError("Document dataset scope must be 'all' or a registered dataset ID.")
    format_scope = normalize_format_scope(format_scope, Path(original_filename).name)

    digest = _sha256(source_path)
    existing = db.get_document_by_hash(
        digest, dataset_scope=dataset_scope, format_scope=format_scope
    )
    if existing is None:
        old_filename_record = db.find_document_by_filename(Path(original_filename).name)
        if old_filename_record and Path(old_filename_record["stored_path"]).exists():
            if _sha256(Path(old_filename_record["stored_path"])) == digest:
                db.update_document_hash(old_filename_record["document_id"], digest)
                existing = db.get_document_by_hash(
                    digest, dataset_scope=dataset_scope, format_scope=format_scope
                )
    if existing and not force_reindex:
        return {
            "document_id": existing["document_id"],
            "filename": existing["filename"],
            "kind": existing["kind"],
            "status": existing["status"],
            "already_ingested": True,
            "chunks_indexed": existing.get("chunk_count", 0),
            "dataset_scope": existing.get("dataset_scope", dataset_scope),
            "format_scope": existing.get("format_scope", format_scope),
        }

    if existing and existing.get("kind") == "tabular":
        return {
            "document_id": existing["document_id"],
            "filename": existing["filename"],
            "kind": existing["kind"],
            "status": existing["status"],
            "already_ingested": True,
            "chunks_indexed": existing.get("chunk_count", 0),
            "message": "This tabular file is already imported; use a new file/version to add another table.",
        }

    document_to_replace = existing if existing and force_reindex else None
    document_id = str(uuid.uuid4())
    target_dir = settings.data_dir / "workspaces" / "cricket" / "originals"
    target_dir.mkdir(parents=True, exist_ok=True)
    stored_path = target_dir / f"{document_id}_{Path(original_filename).name}"
    shutil.copy2(source_path, stored_path)
    kind = "tabular" if ext in TABULAR_EXTENSIONS else "document"
    db.add_document(
        document_id, "cricket", Path(original_filename).name,
        str(stored_path), kind, "processing", digest, dataset_scope, format_scope,
    )

    kind = "tabular" if ext in TABULAR_EXTENSIONS else "document"
    try:
        if kind == "tabular":
            tables = tabular.ingest_tabular(stored_path, Path(original_filename).name, document_id)
            db.update_document_status(document_id, "ready")
            return {
                "document_id": document_id,
                "filename": original_filename,
                "kind": kind,
                "status": "ready",
                "tables_created": tables,
                "chunks_indexed": 0,
                "already_ingested": False,
            }

        items = documents.extract_document_items(stored_path)
        chunks = chunk_items(items)
        if not chunks:
            raise ValueError("No extractable text was found in this document.")

        rows: list[dict[str, Any]] = []
        for chunk in chunks:
            rows.append({
                "chunk_id": chunk["chunk_id"],
                "workspace_id": "cricket",
                "document_id": document_id,
                "filename": Path(original_filename).name,
                "page_number": chunk.get("page_number"),
                "section": chunk.get("section"),
                "content": chunk["content"],
                "dataset_scope": dataset_scope,
                "format_scope": format_scope,
            })

        for start in range(0, len(rows), 24):
            batch = rows[start:start + 24]
            vectors = embed([row["content"] for row in batch])
            points = [
                models.PointStruct(
                    id=row["chunk_id"],
                    vector=vector,
                    payload=row,
                )
                for row, vector in zip(batch, vectors)
            ]
            upsert(points)
            logger.info(
                "DOCUMENT_EMBED_BATCH document_id=%s batch_start=%s batch_size=%s",
                document_id, start, len(batch),
            )

        db.add_chunks(rows)
        pages = sorted({row["page_number"] for row in rows if row.get("page_number") is not None})
        db.update_document_status(
            document_id,
            "ready",
            chunk_count=len(rows),
            page_count=len(pages),
        )
        if document_to_replace:
            old_id = document_to_replace["document_id"]
            delete_document_vectors(old_id)
            db.delete_document_metadata(old_id)
            old_path = Path(document_to_replace["stored_path"])
            if old_path != stored_path:
                old_path.unlink(missing_ok=True)
        logger.info(
            "DOCUMENT_INGESTED document_id=%s filename=%s chunks=%s pages=%s sha256=%s",
            document_id, original_filename, len(rows), len(pages), digest,
        )
        return {
            "document_id": document_id,
            "filename": original_filename,
            "kind": kind,
            "status": "ready",
            "chunks_indexed": len(rows),
            "page_count": len(pages),
            "dataset_scope": dataset_scope,
            "format_scope": format_scope,
            "already_ingested": False,
        }
    except Exception:
        # Remove any partially-upserted vectors for the new document. Keep its failed
        # metadata row for diagnostics; an older successfully indexed copy is retained.
        try:
            delete_document_vectors(document_id)
        except Exception:
            logger.exception("PARTIAL_QDRANT_CLEANUP_FAILED document_id=%s", document_id)
        try:
            db.delete_document_chunks(document_id)
        except Exception:
            logger.exception("PARTIAL_SQLITE_CHUNK_CLEANUP_FAILED document_id=%s", document_id)
        db.update_document_status(document_id, "failed")
        logger.exception("DOCUMENT_INGEST_FAILED document_id=%s filename=%s", document_id, original_filename)
        raise


def delete_document(document_id: str) -> dict[str, Any]:
    """Delete a document from Qdrant, SQLite/FTS, uploaded-table storage and disk."""
    document = db.get_document(document_id)
    if document is None:
        raise KeyError(f"Document not found: {document_id}")

    # Remove vector points before deleting metadata, so a Qdrant failure is retryable.
    # Tabular uploads do not create Qdrant vectors.
    if document.get("kind") == "document" or int(document.get("chunk_count") or 0) > 0:
        delete_document_vectors(document_id)

    removed_tables: list[str] = []
    if document.get("kind") == "tabular":
        removed_tables = tabular.delete_document_tables(document_id)

    deleted_record = db.delete_document_metadata(document_id)
    stored_path = Path(document.get("stored_path", "")).resolve()
    data_root = settings.data_dir.resolve()
    if stored_path.exists() and stored_path.is_relative_to(data_root):
        stored_path.unlink(missing_ok=True)

    extracted_dir = (settings.data_dir / "workspaces" / "cricket" / "extracted" / document_id).resolve()
    if extracted_dir.exists() and extracted_dir.is_relative_to(data_root):
        shutil.rmtree(extracted_dir, ignore_errors=True)

    logger.info(
        "DOCUMENT_DELETED document_id=%s filename=%s kind=%s tables=%s",
        document_id, document.get("filename"), document.get("kind"), removed_tables,
    )
    return {
        "document_id": document_id,
        "filename": document.get("filename"),
        "kind": document.get("kind"),
        "deleted": bool(deleted_record),
        "tables_deleted": removed_tables,
    }
