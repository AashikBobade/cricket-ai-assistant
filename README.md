# Cricket AI Assistant

Cricket AI is a local, evidence-grounded assistant for cricket statistics and cricket reference documents. It combines SQL over imported match data with retrieval-augmented generation (RAG) over documents you upload. A local language model plans the work and explains document evidence; it does not get to invent a scorecard, match result, statistic, rule citation, or live update.

The application is designed for private, single-machine use. By default, the chat model and embedding model run through Ollama on the same machine, Qdrant runs in Docker on loopback, and the application API listens on loopback. Answers use local imported snapshots and indexed files. There is no live-score or hidden web-answering path.

## What it can do

- Query imported Cricsheet match and ball-by-ball archives for match counts, results, player statistics, rankings, team appearances, and other schema-supported analytics.
- Search uploaded cricket Laws, playing conditions, scorecards, and reference documents with hybrid vector and keyword retrieval, then compose an answer grounded in retrieved passages with citations.
- Keep conversation history and compact query evidence so a follow-up can resolve a reference or a clarification without carrying every old filter into a new question.
- Import multiple versioned match datasets, select their scope, inspect coverage and row counts, and remove an import or document from the local workspace.
- Return a clarification or an explicit data limitation when an identity, fixture, field, document, or result cannot be verified.

Statistics and document answers are bounded by what has been imported. More data improves coverage, but cannot make a missing field available or correct an ambiguous request by itself.

## How a question is answered

```text
Streamlit UI
  │ POST /chat
  ▼
FastAPI loads bounded conversation history and the selected dataset scope
  ▼
LLM tool planner receives the live schema, local catalogue, recent evidence, and resolved identities
  ├── SQL ──► validate one read-only source query ──► execute in scoped DuckDB ──► validate rows ──► render
  ├── RAG ──► hybrid search over eligible indexed documents ──► local synthesis ──► citation/claim checks
  ├── clarify ──► ask for the missing entity, scope, fixture, or evidence
  └── general ──► answer workspace/runtime questions from application metadata
  ▼
SQLite stores the conversation, plan, evidence, and provenance
```

The tool planner chooses an evidence action; it does not write the final answer. If the tool planner is unavailable or returns an invalid plan, a structured parser/compiler path can keep common analytics available. Deterministic code is responsible for entity resolution, query safety, dataset isolation, cricket metric checks, evidence validation, and rendering—not a library of question/answer pairs.

### Structured analytics: SQL and NL2SQL

1. The request is parsed with the conversation and the current import catalogue. Player mentions can be resolved against the sourced Cricsheet People Register and scorecard labels; competition names are resolved against the imported catalogue.
2. The planner sees the actual `matches` and `deliveries` schemas. It proposes one SELECT, or separate single-source SELECTs when the request genuinely needs multiple sources.
3. SQLGlot parses the SQL. The validator rejects writes, multiple statements, unregistered tables, external functions, joins, unsafe subqueries, invalid metric construction, and query shapes that contradict the requested operation. A row limit and execution timeout are applied.
4. SQL runs against dataset-scoped DuckDB views. A failed planner query can receive one repair attempt using the database error and current schema. Invalid or unverifiable results are not converted into plausible answers.
5. The response is rendered from the executed rows. Examples of field semantics: player batting totals use `SUM(batter_runs)`; bowler wickets use `SUM(bowler_wickets)`; match totals use match rows; and a head-to-head request filters both teams in either order and returns fixture rows instead of a team-win leaderboard.

`matches_all` and `deliveries_all` are append-only normalized tables. The query-facing `matches` and `deliveries` views apply the selected dataset scope before a question is executed. Cross-table work is split into independent queries and combined in orchestration by stable dataset and match keys; analytics SQL is not allowed to join match rows to delivery rows.

### Document questions: RAG

1. Uploading a document extracts text and page/section metadata. Chunking respects document structure, configured size and overlap, and character limits.
2. The text is embedded with the configured local Ollama embedding model. Vectors and payloads go to Qdrant; chunk text, document metadata, and a SQLite FTS5 keyword index remain available locally.
3. At question time, SQLite determines which documents are eligible for the selected dataset and format. Retrieval combines dense Qdrant candidates and keyword candidates using reciprocal-rank fusion, then reranks for query and terminology overlap.
4. The local chat model drafts an answer from retrieved passages. Citation and numeric checks validate the result. If synthesis cannot be verified, the system uses a labelled extractive response when possible or withholds the unsupported answer.

Document scope matters: a rule answer should identify the supporting document and format/version. The RAG path does not silently browse the web or substitute one format's playing conditions for another.

### Quick and Deep modes

Both modes use the same planner, SQL/RAG tools, safety checks, evidence requirements, and response validation. The mode changes inference/retrieval settings, not the evidence standard.

| Mode | Behavior |
| --- | --- |
| **Quick** | Uses the normal local-model settings, does not enable model thinking by default, and retrieves up to 8 passages per requested format. This is the everyday lower-latency path. |
| **Deep** | Uses the same evidence pipeline, can enable local-model thinking with `LLM_THINK_DEEP=true`, retrieves up to 10 passages per requested format, and returns a task/progress trace in the response. Thinking is off by default because it can add latency and memory pressure. |

Deep mode does not bypass SQL validation, add live data, or guarantee that a question can be answered from missing evidence. For cross-table analytics the planner can request independent SQL queries, which are validated and merged using match keys.

## Technology stack

| Technology | Where it is used |
| --- | --- |
| Python 3.12 | Application, ingestion, planning, evaluation, and scripts. |
| Streamlit | Local chat interface, dataset manager, document manager, and conversation display in `frontend/app.py`. |
| FastAPI + Uvicorn | REST API, uploads, health checks, chat orchestration, and persistence in `backend/main.py`. |
| Ollama | Local chat/planning/synthesis model and local text embedding model through `backend/services/llm.py`. Defaults are `qwen3.5:4b` and `nomic-embed-text:v1.5`. |
| DuckDB | Normalized Cricsheet match and delivery storage; read-only analytics over dataset-scoped views. |
| SQLGlot | SQL parsing, AST validation, schema/table restrictions, metric semantics, and safe query limits. |
| Qdrant | Local vector storage and dense retrieval for document chunks. The provided Compose file binds the service to loopback. |
| SQLite + FTS5 | Conversations/messages, dataset and document registries, chunk metadata, lexical search, and application metadata. |
| Pandas, PyArrow, OpenPyXL | Tabular file parsing and file/table ingestion where needed. |
| pytest and evaluation scripts | Unit/regression checks, fixed SQL fixtures, planner evaluation, retrieval evaluation, and live-catalogue validation. |

`requirements.txt` also declares LangGraph. The current request path is orchestrated directly in `backend/agents/graph.py`; the declared dependency is not the active runtime graph engine.

## Repository map

```text
backend/
  agents/graph.py             Request orchestration, SQL/RAG execution, synthesis, and response checks
  domains/cricket/            Cricsheet archive parsing and cricket-domain ingestion
  entities/                   Player, competition, team, and identity resolution
  query/                      QueryPlan, LLM tool planner, structured parser, SQL compiler, answer renderer
  services/                   Dataset storage, SQL execution, RAG, document ingestion, tabular ingestion, Ollama/Qdrant clients
  db.py                       SQLite metadata, conversations, document and dataset records
  main.py                     FastAPI application and HTTP routes
  config.py                   Environment-backed application settings
frontend/
  app.py                      Streamlit interface
  dataset_import_state.py     Dataset import feedback/reset state helpers
data/                         Local databases, imported archives, uploaded files, and Qdrant storage (ignored by Git)
docs/                         Architecture, data, identity, logging, and historical patch documentation
evaluation/                   Question sets, evaluation runners, and generated reports
scripts/                      Local start, migration, validation, reindex, and trace utilities
tests/                        Automated test suite
docker-compose.yml            Local Qdrant service
requirements*.txt             Runtime and optional dependency sets
```

Important runtime boundaries and data details are described in [the data catalogue](docs/DATA_CATALOG.md), [player identity and SQL](docs/PLAYER_IDENTITY_AND_SQL.md), [competition registry](docs/COMPETITION_REGISTRY.md), and [logging guide](docs/LOGGING.md). Historical overlay instructions are archived in [docs/patch-notes](docs/patch-notes/README.md); they are not the current installation guide.

## Local setup

Prerequisites: Python 3.12, Ollama with the configured chat and embedding models, Docker Desktop, and enough local disk for imported archives, indexes, and model files. For document retrieval, start Qdrant with the included Compose configuration.

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` if your local model names or service addresses differ. Start Ollama and download/serve the chat and embedding models named in that file. Start Qdrant:

```bash
docker compose up -d
```

Run the API and UI in separate terminals from the repository root:

```bash
# Terminal 1
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# Terminal 2
source .venv/bin/activate
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The Streamlit command must run with the repository root as its working directory so Python can import the `frontend` package. The API defaults to `http://127.0.0.1:8000`; set `API_URL` if it is hosted elsewhere.

The API health endpoint is `http://127.0.0.1:8000/health`; FastAPI's interactive API page is `http://127.0.0.1:8000/docs`. A backend can start with Qdrant unavailable, but document retrieval will not be ready until Qdrant is healthy.

## Data and document ingestion

### Match data

Use the Datasets page to upload a Cricsheet JSON ZIP and choose a display name. Imports are stored as separate dataset versions with source hashes and catalogue metadata. The importer normalizes match and delivery records into DuckDB and updates the local dataset registry. Reimporting an identical archive is detected by its fingerprint.

The available statistics depend on fields present in the imported snapshot. Event stage, fixture number, format, season, team labels, and player identifiers are retained when supplied by the source. A player alias is resolved to an imported scorecard identity; the statistic itself is still computed from imported delivery rows.

### Cricket documents

Use the Knowledge Base page to upload supported reference files. Select a dataset scope and format when the document is specific to one import or format; use global scope only when it applies broadly. Extraction, chunking, embedding, and indexing run locally. Re-index an identical file only for a deliberate index refresh or after changing extraction/chunk settings.

Deleting a dataset or document is permanent. Dataset deletion also removes documents scoped only to that dataset, but keeps global documents. Existing conversation text is retained; stored source references to a deleted document are pruned.

## Configuration

`.env.example` documents the supported settings. Important groups include:

- Model and inference: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `EMBEDDING_MODEL`, `LLM_NUM_CTX`, `LLM_NUM_PREDICT`, `LLM_TEMPERATURE`, and `LLM_THINK_QUICK`/`LLM_THINK_DEEP`.
- Planner: `LLM_TOOL_PLANNER_ENABLED`, planner timeout, and schema context budget.
- Vector store: `QDRANT_URL` and `QDRANT_COLLECTION`.
- Storage and uploads: `DATA_DIR` and `MAX_UPLOAD_MB`.
- Retrieval: chunk size/overlap, dense and keyword candidate counts, top-k, and minimum score.
- SQL: row limit, timeout, retry setting, DuckDB memory limit, and thread count.
- Conversation: maximum history messages and character budget.

Defaults target a local Apple Silicon setup, but they are environment settings rather than hardware requirements. Keep model changes separate from logic changes when measuring answer quality.

## Logs, testing, and evaluation

The main backend log is `logs/cricket-ai.log`, a structured JSON Lines log with request/conversation IDs, route and operation, SQL previews, returned rows, stage timings, retrieval sources, warnings, and validation outcomes. Follow it with:

```bash
tail -f logs/cricket-ai.log
```

Inspect one request with:

```bash
python scripts/show_request_trace.py --latest
python scripts/show_request_trace.py <request-id>
```

Run the automated suite from the project root:

```bash
source .venv/bin/activate
python -m compileall -q backend frontend scripts tests evaluation
pytest -q
```

The `evaluation/` directory contains planner benchmarks, SQL fixtures, a retrieval evaluation runner, and live-catalogue checks. Evaluation prompts and expected evidence belong in those files, not in production question/answer branches. Some evaluation commands require the local database, Ollama, or Qdrant to be running; consult [evaluation/README.md](evaluation/README.md) before running them.

## Privacy and answer limits

- Local databases, conversation history, uploaded files, vectors, logs, and model files are stored under ignored local directories. Do not add them to Git.
- The default application URLs bind to loopback. Do not expose the development server to a network without adding authentication, authorization, request limits, and deployment hardening.
- No live web, public score feed, or external answer source is connected to the normal chat path.
- A confident-looking plan is not evidence. An answer should be based on executed SQL rows, cited retrieved passages, or explicit local application metadata.
- An empty import, missing field, unrecognized entity, ambiguous fixture, or unsupported document claim should be surfaced as a limitation or clarification.

## Documentation layout

- `README.md` is the maintained, complete description of the current project: setup, architecture, data flow, stack, configuration, and operation.
- `docs/` contains focused reference documents about specific components and local operations.
- `docs/patch-notes/` preserves the historical versioned overlay/readme files. These are archives, not current project descriptions.
- `evaluation/README.md` documents evaluation assets; `scripts/quantization/README.md` documents that specialized script area.
- `docs/PROJECT_GUIDE_LOCAL.md` is a detailed personal guide in this checkout. It is ignored by Git and is not required for the project README to make sense.

Update the root README when the project's architecture, supported features, setup, or operating model changes. For a narrow code correction, add a dated/versioned note under `docs/patch-notes/` only when the change needs a durable migration or operator note; do not replace the project overview with a patch summary.
