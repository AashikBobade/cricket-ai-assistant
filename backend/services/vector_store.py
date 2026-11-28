"""Qdrant vector storage with one-time collection/index initialization.

Filtering is driven by SQLite's document registry: only document IDs that are
eligible for the requested dataset and cricket format are searched. This avoids
relying on stale/missing payload fields in older Qdrant points.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from qdrant_client import QdrantClient, models

from backend.config import settings

logger = logging.getLogger("cricket.rag")
_client: QdrantClient | None = None
_ready = False
_ready_lock = threading.Lock()


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url, timeout=30)
    return _client


def ensure_collection(*, force: bool = False) -> None:
    """Create the collection and missing payload indexes once per process.

    Previously this function attempted to create payload indexes on every query
    and every upsert. The cached guard removes that repeated network overhead.
    """
    global _ready
    if _ready and not force:
        return
    with _ready_lock:
        if _ready and not force:
            return
        qdrant = client()
        if not qdrant.collection_exists(settings.qdrant_collection):
            qdrant.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=models.VectorParams(
                    size=settings.embedding_dim,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info("QDRANT_COLLECTION_CREATED name=%s", settings.qdrant_collection)

        collection = qdrant.get_collection(settings.qdrant_collection)
        existing_indexes = set((collection.payload_schema or {}).keys())
        required_indexes = {
            "workspace_id": models.PayloadSchemaType.KEYWORD,
            "document_id": models.PayloadSchemaType.KEYWORD,
            "filename": models.PayloadSchemaType.KEYWORD,
            "dataset_scope": models.PayloadSchemaType.KEYWORD,
            "format_scope": models.PayloadSchemaType.KEYWORD,
        }
        created: list[str] = []
        failed: list[str] = []
        for field_name, schema in required_indexes.items():
            if field_name in existing_indexes:
                continue
            try:
                qdrant.create_payload_index(
                    collection_name=settings.qdrant_collection,
                    field_name=field_name,
                    field_schema=schema,
                    wait=True,
                )
                created.append(field_name)
            except Exception:
                # Payload indexes improve filter performance but are not required
                # for correctness. Do not retry index creation on every chat request.
                failed.append(field_name)
                logger.exception(
                    "QDRANT_PAYLOAD_INDEX_CREATE_FAILED collection=%s field=%s; "
                    "queries will continue without this performance index",
                    settings.qdrant_collection,
                    field_name,
                )
        logger.info(
            "QDRANT_SCHEMA_READY collection=%s existing_indexes=%s created_indexes=%s failed_indexes=%s",
            settings.qdrant_collection,
            sorted(existing_indexes),
            created,
            failed,
        )
        # Mark initialization complete even if a non-essential payload index
        # failed. This prevents repeated create-index calls on every retrieval.
        _ready = True


def build_search_filter(
    workspace_id: str,
    document_ids: list[str] | None = None,
) -> models.Filter | None:
    """Restrict search to a workspace and SQLite-approved document IDs."""
    if document_ids is not None and not document_ids:
        return None
    must = [
        models.FieldCondition(
            key="workspace_id",
            match=models.MatchValue(value=workspace_id),
        )
    ]
    if document_ids is not None:
        must.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(any=document_ids),
            )
        )
    return models.Filter(must=must)


def upsert(points: list[models.PointStruct]) -> None:
    if not points:
        return
    ensure_collection()
    client().upsert(
        collection_name=settings.qdrant_collection,
        points=points,
        wait=True,
    )


def search(
    workspace_id: str,
    vector: list[float],
    limit: int = 10,
    *,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    ensure_collection()
    if document_ids is not None and not document_ids:
        return []
    query_filter = build_search_filter(workspace_id, document_ids)
    result = client().query_points(
        collection_name=settings.qdrant_collection,
        query=vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return [
        {
            **(point.payload or {}),
            "score": float(point.score),
            "chunk_id": (point.payload or {}).get("chunk_id", str(point.id)),
        }
        for point in result.points
    ]


def delete_document(document_id: str) -> int:
    """Delete all vector points belonging to exactly one document."""
    qdrant = client()
    if not qdrant.collection_exists(settings.qdrant_collection):
        return 0
    qdrant.delete(
        collection_name=settings.qdrant_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ])
        ),
        wait=True,
    )
    return 1


def delete_dataset_scope(dataset_id: str) -> None:
    """Remove dataset-scoped points, including points whose SQLite row is missing."""
    qdrant = client()
    if not qdrant.collection_exists(settings.qdrant_collection):
        return
    qdrant.delete(
        collection_name=settings.qdrant_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(
                    key="dataset_scope",
                    match=models.MatchValue(value=dataset_id),
                )
            ])
        ),
        wait=True,
    )


def health() -> dict[str, Any]:
    try:
        client().get_collections()
        return {"ok": True, "collection_ready": _ready}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
