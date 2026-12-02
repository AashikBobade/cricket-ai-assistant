import logging
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import db
from backend.agents.graph import run_chat
from backend.config import settings
from backend.logging_config import configure_logging
from backend.observability import bind_log_context, log_event
from backend.models import ChatRequest, ConversationCreate
from backend.services import dataset_store
from backend.services.ingestion import ingest_file
from backend.services.llm import health as ollama_health
from backend.services.vector_store import ensure_collection as ensure_qdrant_collection
from backend.services.vector_store import health as qdrant_health

configure_logging()
logger = logging.getLogger("backend.main")

# Runtime readiness is explicit: the API may remain available in degraded mode,
# but the startup/health status must never imply Qdrant is ready when it is not.
_runtime_state = {"qdrant_ready": False, "startup_complete": False}

app = FastAPI(
    title="Cricket AI",
    version="1.5.0",
    description="Local cricket analytics and document-grounded knowledge assistant.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    db.init_db()
    try:
        ensure_qdrant_collection()
        _runtime_state["qdrant_ready"] = True
    except Exception:
        _runtime_state["qdrant_ready"] = False
        logger.exception("QDRANT_SCHEMA_INITIALIZATION_FAILED")
    try:
        migrated = dataset_store.migrate_legacy_datasets()
        if migrated:
            logger.info("LEGACY_DATASET_MIGRATION_COMPLETE count=%s", len(migrated))
    except Exception:
        # Do not make the API unavailable; surface the problem in the unified log/console.
        logger.exception("LEGACY_DATASET_MIGRATION_FAILED")
    try:
        from backend.entities.catalog import refresh_player_catalog
        refresh_player_catalog(limit=200)
    except Exception:
        logger.exception("PLAYER_CATALOG_REFRESH_FAILED")
    _runtime_state["startup_complete"] = True
    startup_status = "ready" if _runtime_state["qdrant_ready"] else "degraded"
    logger.info(
        "CRICKET_AI_STARTED version=1.5.0 status=%s qdrant_ready=%s metadata_db=%s duckdb=%s datasets=%s",
        startup_status,
        _runtime_state["qdrant_ready"],
        settings.metadata_db,
        settings.cricket_db,
        len(db.list_datasets()),
    )


@app.get("/")
def root() -> dict[str, str]:
    return {"name": settings.app_name, "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict:
    ollama_status = ollama_health()
    qdrant_status = qdrant_health()
    installed_models = {str(name) for name in ollama_status.get("models", []) if name}
    requested_model = str(settings.ollama_model)
    ollama_status["configured_model"] = settings.ollama_model
    ollama_status["configured_model_ready"] = requested_model in installed_models
    qdrant_collection_ready = bool(qdrant_status.get("ok") and qdrant_status.get("collection_ready"))
    core_services_ready = bool(
        ollama_status.get("ok") and ollama_status.get("configured_model_ready") and qdrant_collection_ready
    )
    return {
        "status": "healthy" if core_services_ready else "degraded",
        "api": True,
        "startup_complete": _runtime_state["startup_complete"],
        "ollama": ollama_status,
        "qdrant": qdrant_status,
        "datasets": len(db.list_datasets()),
        "documents": len(db.list_documents("cricket")),
    }


@app.get("/datasets")
def list_datasets() -> list[dict]:
    return dataset_store.list_datasets()


@app.get("/documents")
def list_documents() -> list[dict]:
    return db.list_documents("cricket")


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    from backend.services.ingestion import delete_document as delete_document_service

    try:
        return delete_document_service(document_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("DOCUMENT_DELETE_FAILED document_id=%s", document_id)
        raise HTTPException(status_code=500, detail=f"Document deletion failed: {exc}") from exc


@app.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict:
    try:
        return dataset_store.delete_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("DATASET_DELETE_FAILED dataset_id=%s", dataset_id)
        raise HTTPException(status_code=500, detail=f"Dataset deletion failed: {exc}") from exc


@app.get("/tables")
def list_tables(dataset_id: str = "all") -> list[dict]:
    tables = dataset_store.table_counts(dataset_id)
    tables.extend([item for item in db.list_tables("cricket") if item["table_name"] not in {"matches", "deliveries"}])
    return tables


@app.post("/cricsheet/import")
def import_cricsheet(
    file: UploadFile = File(...),
    dataset_name: str = Form(default=""),
) -> dict:
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Upload a Cricsheet JSON ZIP archive.")
    temporary_path: Path | None = None
    try:
        content = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail="ZIP exceeds upload limit.")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as handle:
            handle.write(content)
            temporary_path = Path(handle.name)
        result = dataset_store.import_cricsheet_zip(
            temporary_path,
            dataset_name.strip() or Path(file.filename).stem,
            source_filename=Path(file.filename).name,
        )
        logger.info(
            "CRICSHEET_IMPORT_API request_id=%s name=%s already_imported=%s matches=%s deliveries=%s",
            uuid.uuid4(), result.get("dataset_name"), result.get("already_imported", False),
            result.get("matches_count", result.get("matches_loaded", 0)),
            result.get("deliveries_count", result.get("deliveries_loaded", 0)),
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("CRICSHEET_IMPORT_FAILED filename=%s", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        file.file.close()
        if temporary_path:
            temporary_path.unlink(missing_ok=True)


@app.post("/documents/upload")
def upload_document(
    file: UploadFile = File(...),
    force_reindex: bool = Form(default=False),
    dataset_scope: str = Form(default="all"),
    format_scope: str = Form(default="AUTO"),
) -> dict:
    filename = Path(file.filename or "upload.bin").name
    extension = Path(filename).suffix.lower()
    temporary_path: Path | None = None
    try:
        content = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds upload limit.")
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as handle:
            handle.write(content)
            temporary_path = Path(handle.name)
        result = ingest_file(
            temporary_path,
            "cricket",
            filename,
            force_reindex=force_reindex,
            dataset_scope=dataset_scope,
            format_scope=format_scope,
        )
        logger.info(
            "DOCUMENT_UPLOAD_API document_id=%s filename=%s status=%s chunks=%s dataset_scope=%s format_scope=%s already_ingested=%s",
            result.get("document_id"), filename, result.get("status"),
            result.get("chunks_indexed", 0), result.get("dataset_scope"),
            result.get("format_scope"), result.get("already_ingested", False),
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("DOCUMENT_UPLOAD_FAILED filename=%s", filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        file.file.close()
        if temporary_path:
            temporary_path.unlink(missing_ok=True)


@app.get("/conversations")
def conversations() -> list[dict]:
    return db.list_conversations()


@app.post("/conversations")
def create_conversation(body: ConversationCreate) -> dict:
    return db.create_conversation(body.title)


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> dict:
    conversation = db.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str) -> dict[str, bool]:
    if db.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.delete_conversation(conversation_id)
    return {"deleted": True}


@app.post("/chat")
def chat_endpoint(body: ChatRequest) -> dict:
    conversation = db.get_conversation(body.conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    history = []
    for item in conversation["messages"]:
        query_plan = item.get("query_plan") or {}
        rows = (item.get("rows") or [])[:8]
        semantic_summary = None
        if item.get("role") == "assistant" and query_plan:
            semantic_summary = {
                "route": query_plan.get("route"),
                "metric": query_plan.get("metric"),
                "operation": query_plan.get("operation"),
                "entity": query_plan.get("entity"),
                "competition": query_plan.get("competition"),
                "season": query_plan.get("season"),
                "scope": (item.get("provenance") or {}).get("dataset_scope"),
                "result_columns": list(rows[0].keys()) if rows else [],
                "result_sample": rows[:2],
            }
        history.append({
            "role": item["role"],
            "content": item["content"],
            "sql": item.get("sql"),
            "rows": rows,
            "sources": (item.get("sources") or [])[:4],
            "query_plan": query_plan,
            "semantic_summary": semantic_summary,
        })
    db.append_message(body.conversation_id, "user", body.question, mode=body.mode)
    request_id = str(uuid.uuid4())
    # Keep the context active through persistence and exception handling so every
    # event for this API request is searchable in the same unified trace.
    with bind_log_context(
        request_id=request_id, conversation_id=body.conversation_id, mode=body.mode
    ):
        try:
            log_event(
                logger, "CHAT_ENDPOINT_RECEIVED", request_id=request_id,
                conversation_id=body.conversation_id, mode=body.mode,
                dataset_scope=body.dataset_scope, question=body.question[:500],
                history_messages=len(history),
            )
            result = run_chat(
                body.question,
                body.mode,
                history,
                dataset_scope=body.dataset_scope,
                request_id=request_id,
                conversation_id=body.conversation_id,
            )
            db.append_message(
                body.conversation_id,
                "assistant",
                result["answer"],
                mode=body.mode,
                route=result.get("route"),
                sql=result.get("sql"),
                rows=result.get("rows"),
                sources=result.get("sources"),
                tasks=result.get("tasks"),
                warnings=result.get("warnings"),
                query_plan=result.get("query_plan"),
                provenance=result.get("provenance"),
            )
            log_event(
                logger, "CHAT_ENDPOINT_PERSISTED", request_id=request_id,
                conversation_id=body.conversation_id, route=result.get("route"),
                answer_chars=len(str(result.get("answer") or "")),
            )
            return {**result, "conversation_id": body.conversation_id}
        except Exception as exc:
            logger.exception("CHAT_ENDPOINT_FAILED request_id=%s conversation_id=%s", request_id, body.conversation_id)
            error_message = (
                "The chat request failed. Inspect logs/cricket-ai.log and search by "
                "request_id for the complete trace."
            )
            db.append_message(
                body.conversation_id,
                "assistant",
                error_message,
                mode=body.mode,
                warnings=[str(exc)],
            )
            raise HTTPException(status_code=500, detail=error_message) from exc
