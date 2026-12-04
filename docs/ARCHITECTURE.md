# Runtime architecture

Cricket AI is a local, evidence-first application with two primary data paths: structured analytics in DuckDB and document retrieval over Qdrant plus SQLite FTS5. The LLM plans which evidence tool to use and, for document questions, synthesizes from retrieved passages. SQL and RAG evidence is validated before it can support an answer.

## Request path

```text
Streamlit frontend/app.py
  → FastAPI backend/main.py (/chat)
  → bounded conversation/evidence context from SQLite
  → entity and scope resolution
  → primary JSON planner in backend/query/tool_planner.py
       ├─ SQL → SQLGlot validation → scoped DuckDB views → result validation/rendering
       ├─ RAG → document eligibility → Qdrant + FTS5 hybrid retrieval → local synthesis/validation
       ├─ clarify → request one missing entity/scope/fixture
       └─ general → local workspace metadata or bounded local-model response
  → persist answer, plan, evidence and provenance
```

If the primary tool planner is unavailable or invalid, `backend/query/planner.py` classifies explicit request shapes and can use a schema-grounded SQL fallback. `backend/query/compiler.py` compiles well-defined generic operations; `backend/services/nl2sql.py` owns query safety, execution, repair, and result-shape checks. This is a Python orchestration module in `backend/agents/graph.py`; the `langgraph` package is declared in requirements but is not used as the active runtime graph engine.

## Structured data path

- Cricsheet imports are parsed by `backend/domains/cricket/ingest_cricsheet.py` and stored in append-only normalized tables `matches_all` and `deliveries_all` in DuckDB.
- SQLite records dataset versions, checksums, coverage, and competition inventory.
- `dataset_store` creates scoped `matches` and `deliveries` query views so selected dataset scope is applied before analytics.
- Player identities can be resolved through the sourced Cricsheet People Register and confirmed with imported delivery labels/IDs.
- Each query reads one physical source table. If analysis needs both match and delivery data, the planner emits independent queries and the application combines rows by `(dataset_id, match_id)`.
- SQLGlot parses one read-only query. The validator restricts tables/functions, blocks joins and external access, applies limits/timeouts, validates cricket metric roles, and checks returned evidence. A failed planner query may be repaired once.

## Document path

- Uploads are extracted into structured text and chunked with section/page metadata and overlap.
- Ollama creates local embeddings; Qdrant stores vectors and payloads. SQLite stores chunks and FTS5 lexical search records.
- Retrieval filters documents by active dataset and format scope, merges dense and lexical candidate rankings, and reranks for query relevance.
- A local model composes an answer from retrieved excerpts. Citation and numeric checks run before display; an extractive response or evidence limitation is used when synthesis cannot be verified.

## Quick and Deep modes

Quick and Deep share the same planning, evidence tools, scope boundaries, and validation. Quick uses up to eight final retrieved passages per format and normal inference settings. Deep permits up to ten passages per format, can enable Ollama thinking with `LLM_THINK_DEEP`, and adds task status to the response. Deep does not fetch additional live sources or bypass checks.

## Persistence and boundaries

- SQLite: conversations, messages, document metadata, chunks/FTS, dataset registry, and uploaded-table catalogue.
- DuckDB: normalized cricket rows, user tabular tables, and sourced player identity snapshots.
- Qdrant: local document vectors. The supplied Compose file binds its ports to loopback and stores its files below ignored `data/qdrant/`.
- Filesystem: imported archives, uploaded originals, extracted representations, and logs below `data/` and `logs/`.

No live score API or web-answer source is connected to the ordinary chat request. Local servers default to loopback. See the root README for installation, service commands, and API endpoints.
