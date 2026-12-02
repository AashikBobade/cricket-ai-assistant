# Cricket AI Assistant — Project Guide

## What this project does

Cricket AI is a local cricket assistant with two evidence sources:

1. Structured match and ball-by-ball data, queried through read-only SQL.
2. Uploaded cricket laws, playing conditions, and reference documents, searched through retrieval augmented generation (RAG).

The assistant is intended to answer from its imported local snapshots and indexed documents. It does not silently fetch live scores or use the web as answer evidence.

## How a chat request flows

```text
Streamlit UI
    │ POST /chat
    ▼
FastAPI validates request and loads recent conversation evidence
    ▼
LLM tool planner sees live schema, catalogue, document list, and bounded history
    ├── SQL ──► SQL validation ──► dataset-scoped DuckDB views ──► result checks/rendering
    ├── RAG ──► hybrid retrieval ──► local-model synthesis ──► evidence/citation validation
    ├── Clarify ──► concise question when references/data are ambiguous
    └── General ──► workspace metadata/greeting response
    ▼
FastAPI persists the user/assistant messages, execution evidence, and provenance in SQLite
```

If the tool planner is unavailable or returns an invalid action, the existing structured planner remains as a resilience fallback. The model proposes an action or query; deterministic code enforces table access, SQL safety, dataset scope, cricket field semantics, and evidence requirements.

### SQL path

- `matches` is the match-level view. It contains teams, winner, competition, season, date, and Cricsheet event stage/fixture metadata.
- `deliveries` is the ball-level view. It contains batter, bowler, runs, wickets, extras, and delivery flags.
- The views are scoped to the selected dataset ID or all imported versions before SQL runs.
- SQL is parsed as a single read-only statement, checked against registered tables/functions, given a row limit when missing, and executed with a timeout.
- Wicket statistics use `bowler_wickets`, which records only bowler-credited dismissals. Batter runs use `batter_runs`; team/innings runs use `total_runs`.
- A failed tool-planned query gets one repair attempt with the failure details. The assistant should not invent a result when both attempts fail or return no usable evidence.

### RAG path

- Uploads are extracted into page/section-aware text and chunked with overlap and character guards.
- Text is embedded with the configured local Ollama embedding model and stored in Qdrant. Chunk text and metadata are also recorded in SQLite, including a keyword-search index.
- Retrieval combines vector and keyword candidates, then filters by eligible document IDs, dataset scope, and (when relevant) cricket format.
- The configured local language model synthesizes an answer from retrieved passages. Citation and claim checks run before presenting it; a labelled extractive fallback is used when synthesis cannot be verified.

## Main components

| Location | Responsibility |
| --- | --- |
| `frontend/app.py` | Streamlit chat, dataset manager, and knowledge-base upload UI |
| `backend/main.py` | FastAPI endpoints, health/readiness checks, conversation persistence, uploads |
| `backend/agents/graph.py` | Main planner-to-tool orchestration, RAG synthesis, answer provenance |
| `backend/query/tool_planner.py` | LLM action planner and dynamic schema/document catalogue prompt |
| `backend/query/planner.py` and `compiler.py` | Structured legacy planner and deterministic SQL compiler fallback |
| `backend/services/nl2sql.py` | SQL generation, AST validation, safety checks, execution/retry orchestration |
| `backend/services/dataset_store.py` | Cricsheet import, versioned DuckDB tables, dataset scope, schema/catalogue |
| `backend/domains/cricket/ingest_cricsheet.py` | Cricsheet JSON parsing to match/delivery records |
| `backend/services/ingestion.py` and `documents.py` | File handling, extraction, chunking/index lifecycle |
| `backend/services/retrieval.py` and `vector_store.py` | Hybrid document retrieval and Qdrant access |
| `backend/db.py` | SQLite metadata, conversations, messages, document and dataset registries |
| `backend/entities/resolver.py` and `catalog.py` | Competition/team/player resolution using aliases and imported catalogues |
| `backend/config.py` | Environment-backed model, storage, retrieval, SQL, and history settings |

## Storage and services

- SQLite (`data/metadata.sqlite3`) stores conversations/messages, document metadata/chunks, and the dataset registry.
- DuckDB (`data/cricket/cricket_catalog.duckdb`) stores the normalized `matches_all` and `deliveries_all` append-only tables. Queries read through scoped temporary views.
- Imported Cricsheet archives are kept under `data/cricket/dataset_archives/` with fingerprints and source metadata.
- Original uploaded files and extracted/indexing artifacts are managed below `data/workspaces/cricket/`.
- Qdrant stores document vectors; Ollama serves the local chat and embedding models.
- Logs are written under `logs/`; structured events in `logs/cricket-ai.log` include request IDs, chosen route, SQL, result counts, warnings, and provenance.

Do not commit `.env`, local databases, uploaded documents, model weights, or user conversation data.

## Dataset import and document ingestion

### Cricsheet archive

Use the Datasets workspace in the UI to upload a Cricsheet JSON ZIP. The backend validates the archive, parses match and delivery rows, computes checksums/fingerprints, appends rows, records provenance, and refreshes the player catalogue. Identical archives are detected and are not imported twice.

Existing data can be inspected without changing it using:

```bash
.venv/bin/python scripts/backfill_cricsheet_event_metadata.py
```

The optional `--apply` flag updates existing match rows from archived source metadata. Review the dry-run output before applying it.

### Cricket documents

Upload through the Knowledge Base workspace. Select an explicit dataset scope when a rule/reference document belongs to one import; choose the applicable format (or allow filename detection). A global document can be made available across dataset scopes. Documents are extracted, chunked, embedded, and indexed automatically.

Deletion is permanent: removing a dataset removes its rows and documents scoped only to it; removing a document removes its vectors/chunks and managed file. Global documents are retained when a dataset is deleted.

## Run locally

Prerequisites: Python virtual environment with project dependencies, Ollama with the configured chat and embedding models, and Qdrant. The backend can start in degraded mode if Qdrant is unavailable, but document retrieval will not be ready.

In one terminal:

```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In another terminal:

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

The frontend defaults to `http://127.0.0.1:8000`; set `API_URL` to use another backend address. Open the Streamlit address shown by the command. `GET /health` reports API, configured Ollama model, Qdrant, dataset, and document readiness.

## Important API routes

| Route | Purpose |
| --- | --- |
| `GET /health` | Service and model readiness |
| `GET /datasets`, `GET /tables` | Imported dataset inventory and row counts |
| `POST /cricsheet/import` | Import a Cricsheet ZIP (`file`, optional `dataset_name`) |
| `DELETE /datasets/{dataset_id}` | Permanently remove a dataset snapshot |
| `GET /documents`, `POST /documents/upload` | Document inventory and ingestion |
| `DELETE /documents/{document_id}` | Remove a document and retrieval records |
| `GET/POST /conversations` | List or create conversations |
| `GET/DELETE /conversations/{conversation_id}` | Read or delete a conversation |
| `POST /chat` | Ask a question (`conversation_id`, `question`, `mode`, `dataset_scope`) |

FastAPI’s interactive API page is available at `/docs` while the server is running.

## Configuration overview

Values are read from `.env` with defaults in `backend/config.py`. Important settings include:

- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `EMBEDDING_MODEL`, `LLM_NUM_CTX`
- `QDRANT_URL`, `QDRANT_COLLECTION`
- `DATA_DIR`, upload-size limit
- Chunk size/overlap, retrieval candidate counts and minimum score
- SQL row limit, timeout, DuckDB memory/thread limits, and retry behavior
- Tool planner enabled state, timeout, and schema-context budget
- Maximum conversation messages and history character budget

Keep the first logic benchmark on the current local model before considering a model change. Check available disk before importing more archives or model weights.

## Tests and evaluation

Run the suite from the project root:

```bash
.venv/bin/python -m compileall -q backend frontend scripts tests evaluation
.venv/bin/pytest -q
```

Evaluation assets live under `evaluation/`. Some evaluation scripts use the current local database or local services, while unit tests mock those boundaries. Keep expected test/evaluation cases separate from production route rules so examples improve coverage without hardcoding answers.

## Current boundaries

- No live web or score feed is used to answer a chat question.
- Statistics are limited to imported match snapshots and their fields.
- Rule answers are limited to indexed documents and their stated format/version scope.
- A larger model can improve query planning but cannot restore fields absent from an imported archive or evidence never ingested.
- Results should disclose missing or ambiguous evidence rather than filling it from model memory.

