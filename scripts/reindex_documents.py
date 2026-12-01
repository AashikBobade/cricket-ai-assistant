#!/usr/bin/env python3
"""Rebuild existing document chunks and embeddings with the active ingestion logic.

Run a dry listing first, then use ``--apply`` after confirming the target count.
The original index remains available until each replacement has fully embedded and
been written to both SQLite and Qdrant.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qdrant_client import models

# Running a script places ``scripts/`` (rather than the project root) on
# sys.path. Add the root explicitly so this command works from any shell cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import db
from backend.services.chunking import chunk_items
from backend.services.ingestion import ingest_file
from backend.services.llm import embed
from backend.services.vector_store import (
    client as vector_client,
    delete_document as delete_document_vectors,
    upsert,
)
from backend.config import settings


def _ready_documents(document_id: str | None) -> list[dict]:
    documents = [
        item for item in db.list_documents("cricket")
        if item.get("kind") == "document" and item.get("status") == "ready"
    ]
    if document_id:
        documents = [item for item in documents if item.get("document_id") == document_id]
    return documents


def _source_chunks(document_id: str) -> list[dict]:
    """Read stored text/provenance for a no-parser recovery rebuild."""
    with db.connect() as con:
        rows = con.execute(
            """SELECT page_number, section, content FROM chunks
               WHERE document_id=? ORDER BY page_number, rowid""",
            (document_id,),
        ).fetchall()
    items: list[dict] = []
    for row in rows:
        content = str(row["content"] or "")
        # Old versions used both ``Section:`` and ``Document section:`` headers.
        body = content.split("\n\n", 1)[1] if "\n\n" in content else content
        items.append({
            "text": body,
            "page_number": row["page_number"],
            "section": row["section"] or "Document",
        })
    return items


def _vector_count(document_id: str) -> int:
    result = vector_client().count(
        settings.qdrant_collection,
        count_filter=models.Filter(must=[
            models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id)
            )
        ]),
        exact=True,
    )
    return int(result.count)


def _reindex_from_stored_chunks(document: dict) -> dict:
    """Rebuild a document when its original PDF cannot be re-extracted locally.

    This path is deliberately restricted to indexes with no existing vectors. It
    retains page and section provenance from SQLite and applies the current bounded
    chunker before recreating vectors. A non-empty vector index is not overwritten
    by this fallback because source-file reingestion is the safer transactional path.
    """
    document_id = str(document["document_id"])
    previous_vectors = _vector_count(document_id)
    if previous_vectors:
        raise RuntimeError(
            f"Refusing index-only recovery: {previous_vectors} vectors already exist for {document_id}."
        )
    chunks = chunk_items(_source_chunks(document_id))
    if not chunks:
        raise RuntimeError("No stored chunks were available to rebuild this document.")
    rows = [{
        "chunk_id": chunk["chunk_id"],
        "workspace_id": "cricket",
        "document_id": document_id,
        "filename": document["filename"],
        "page_number": chunk.get("page_number"),
        "section": chunk.get("section"),
        "content": chunk["content"],
        "dataset_scope": document.get("dataset_scope", "all"),
        "format_scope": document.get("format_scope", "ALL_FORMATS"),
    } for chunk in chunks]
    # No existing vectors are allowed, but keep this call explicit in case an
    # interrupted failed run left an empty deletion marker in Qdrant.
    delete_document_vectors(document_id)
    for start in range(0, len(rows), 24):
        batch = rows[start:start + 24]
        vectors = embed([row["content"] for row in batch])
        upsert([
            models.PointStruct(id=row["chunk_id"], vector=vector, payload=row)
            for row, vector in zip(batch, vectors)
        ])
    if _vector_count(document_id) != len(rows):
        raise RuntimeError("Vector count did not match the rebuilt chunk count.")
    db.delete_document_chunks(document_id)
    db.add_chunks(rows)
    pages = {row["page_number"] for row in rows if row.get("page_number") is not None}
    db.update_document_status(document_id, "ready", chunk_count=len(rows), page_count=len(pages))
    return {"filename": document["filename"], "chunks_indexed": len(rows), "page_count": len(pages)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true", help="select every ready document")
    target.add_argument("--document-id", help="select one ready document")
    parser.add_argument("--apply", action="store_true", help="perform the rebuild (otherwise only list targets)")
    parser.add_argument(
        "--from-index", action="store_true",
        help="rebuild from stored chunks when source-PDF extraction is unavailable; only allowed if vectors are absent",
    )
    args = parser.parse_args()

    db.init_db()
    documents = _ready_documents(args.document_id)
    if not documents:
        print("No matching ready document indexes found.")
        return 1 if args.document_id else 0

    for item in documents:
        print(
            f"{item['document_id']}  {item.get('filename')}  "
            f"chunks={item.get('chunk_count', 0)}  format={item.get('format_scope', 'ALL_FORMATS')}"
        )
    if not args.apply:
        print(f"Dry run: {len(documents)} document(s) selected. Re-run with --apply to rebuild them.")
        return 0

    failures = 0
    for item in documents:
        source = Path(str(item.get("stored_path") or ""))
        if not source.is_file():
            failures += 1
            print(f"FAILED {item.get('filename')}: stored source is missing: {source}", file=sys.stderr)
            continue
        try:
            if args.from_index:
                result = _reindex_from_stored_chunks(item)
            else:
                result = ingest_file(
                    source,
                    "cricket",
                    str(item.get("filename") or source.name),
                    force_reindex=True,
                    dataset_scope=str(item.get("dataset_scope") or "all"),
                    format_scope=str(item.get("format_scope") or "ALL_FORMATS"),
                )
            print(
                f"REBUILT {result.get('filename')}  chunks={result.get('chunks_indexed', 0)}  "
                f"pages={result.get('page_count', 0)}"
            )
        except Exception as exc:  # The ingestion service retains the old ready index on failure.
            failures += 1
            print(f"FAILED {item.get('filename')}: {exc}", file=sys.stderr)

    print(f"Completed: {len(documents) - failures} rebuilt, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
