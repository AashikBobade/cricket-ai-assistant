# Cricket AI V1.2.1 — dataset-safe SQL, scoped RAG and provenance

This is a **replacement overlay** for the existing `universal-ai-assistant` project. It does not contain your `.venv`, `.env`, Ollama model files, Docker volumes, DuckDB data, SQLite metadata, uploaded source documents or Qdrant storage.

## What is fixed in V1.2.1

### Dataset storage and the panel discrepancy

- Cricsheet ZIP imports are append-only snapshots in `data/cricket/cricket_catalog.duckdb`.
- The central catalog uses `matches_all` and `deliveries_all`; each row carries `dataset_id` and `dataset_name`.
- SQLite stores dataset name, import time, hash, competitions, seasons and row counts.
- The sidebar shows **Latest**, **All imported datasets**, and each named import separately. The visible table counts follow the selected scope.
- Imports no longer run `CREATE OR REPLACE TABLE matches/deliveries` against the current dataset.
- Startup migrates the old `catalog_v1_backup.duckdb` first (if present), then the current legacy `catalog.duckdb`, into the versioned catalog. Original legacy files are left untouched.
- If the previous IPL catalog had already been overwritten and no backup exists, the lost IPL rows cannot be reconstructed from the SA20 catalog. Re-import the original IPL Cricsheet ZIP.

The screenshot that showed `1,243 matches / 295,732 deliveries` and later `130 matches / 29,020 deliveries` reflects the old destructive-import behaviour, not just a display issue. The new registry separates those imports. If the old 1,243-row snapshot is unavailable, it must be re-imported.

### Document/knowledge scope

- Documents remain independent of match-table imports, so a global cricket rulebook does not disappear when a new dataset is added.
- Each PDF/document can now be scoped to **All Cricket** or one imported dataset.
- For a dataset-specific rulebook/report, select the relevant dataset in **Document knowledge scope** before ingestion.
- Retrieval for one dataset searches both global documents and documents attached to that dataset; it will not silently pull documents attached only to another dataset.
- Existing documents are migrated as global (`all`). Re-index an existing document to attach it to a particular dataset or refresh its page/section provenance.

### SQL and cricket metrics

- Team victories group by `matches.winner`, not by competition.
- Batter runs use `SUM(batter_runs)` and never `SUM(total_runs)`.
- Top-five comparisons no longer exclude wicket deliveries.
- Balls faced use the normalized `balls_faced` flag (wides excluded; wicket deliveries remain included).
- Strike rate is `100 * SUM(batter_runs) / SUM(balls_faced)`.
- Bowler wickets use the normalized `bowler_wickets` field, counting only bowler-credited dismissals.
- IPL/SA20 questions resolve to the imported competition value and dataset, instead of assuming a literal `competition='IPL'` filter.
- A requested competition that is not imported returns an explicit message instead of silently querying another dataset.
- General capability questions do not generate SQL. Explanatory rule questions such as “What happens in a run-out?” route to RAG.
- SQL is parsed/validated as one read-only query and restricted to registered tables. SQL execution timeouts and retries are bounded.

### RAG and citations

- Docling extraction retains page provenance and section headings from structured document items.
- Chunk payloads and SQLite records retain filename, page, section, document ID and dataset scope.
- Dense embeddings are generated for query variants in one Ollama request; dense and FTS results are fused and relevance-filtered.
- Search logs include request ID and top filename/page/section candidates.
- Existing PDF chunks created by the previous flattened-Markdown pipeline still have `page N/A`. Re-index the PDF to refresh them.
- The answer prompt must not invent cricket rules, valid-ball/over interpretations or dismissal mechanics that are not supported by retrieved excerpts.

### Persistence, logs and performance

- Conversation messages, SQL, result rows, sources, mode, route and analysis tasks are saved in SQLite and restored after refresh/restart.
- Quick Mode defaults to thinking off, 4K context and bounded output to reduce latency/memory pressure on the 16 GB M2.
- Deep Mode can enable thinking using `LLM_THINK_DEEP=true`; it may be slower. Deep Mode is a bounded deeper-evidence path, not a fully autonomous multi-agent planner.
- Rotating logs: `logs/app.log`, `logs/sql.log`, `logs/rag.log`, `logs/errors.log`.

## Important data-preservation notes

1. Do not delete `data/`, `.venv/`, `.env`, Ollama model storage, Docker volumes or Qdrant storage.
2. Before installing, check the old DuckDB snapshots:

   ```bash
   ls -lh data/workspaces/cricket/duckdb/catalog*.duckdb
   ```

3. If `catalog_v1_backup.duckdb` exists, startup migration attempts to preserve it as a separate dataset before importing the current legacy catalog.
4. If no backup exists and the old catalog contains only the most recently imported dataset, re-import the original IPL ZIP after installing V1.2.1.
5. Do not import two overlapping ZIPs as separate versions unless you intend the **All imported datasets** scope to include both sets of rows. Exact duplicate archives and identical match fingerprints are detected and skipped.

## Install the overlay on macOS

Stop FastAPI and Streamlit with `Ctrl+C`. Leave Docker and Ollama running.

From your existing project directory:

```bash
cd ~/Downloads/universal-ai-assistant

mkdir -p backup-v1.2.1
cp -R backend frontend scripts tests .env backup-v1.2.1/
```

Download `cricket-ai-v1.2.1-overlay.zip` into `~/Downloads`, then extract it:

```bash
mkdir -p /tmp/cricket-ai-v1.2.1
unzip -o ~/Downloads/cricket-ai-v1.2.1-overlay.zip -d /tmp/cricket-ai-v1.2.1
```

Copy the overlay files into the existing project:

```bash
cp -R /tmp/cricket-ai-v1.2.1/cricket-ai-v1.2.1/backend/. backend/
cp -R /tmp/cricket-ai-v1.2.1/cricket-ai-v1.2.1/frontend/. frontend/
cp -R /tmp/cricket-ai-v1.2.1/cricket-ai-v1.2.1/scripts/. scripts/
cp -R /tmp/cricket-ai-v1.2.1/cricket-ai-v1.2.1/tests/. tests/
```

Keep your existing `.env`. Add or update these values if they are absent:

```dotenv
APP_NAME="Cricket AI Chatbot"
LLM_NUM_CTX=4096
LLM_NUM_PREDICT=384
LLM_THINK_QUICK=false
LLM_THINK_DEEP=false
MAX_HISTORY_MESSAGES=16
MAX_HISTORY_CHARS=4000
RETRIEVAL_TOP_K=6
RETRIEVAL_DENSE_CANDIDATES=16
RETRIEVAL_KEYWORD_CANDIDATES=16
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3.5:4b
EMBEDDING_MODEL=nomic-embed-text:v1.5
EMBEDDING_DIM=768
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=knowledge_chunks
DATA_DIR=data
SQL_RETRY_ONCE=true
```

Activate the existing venv and validate before starting either service:

```bash
source .venv/bin/activate
python -m compileall -q backend frontend scripts tests
pytest -q tests/test_v1_2_logic.py
```

On the packaging environment, the syntax, SQLite persistence, parser and source-level tests passed; the DuckDB/SQLGlot/Qdrant integration test is skipped there because those optional runtime packages are not installed in that environment. Your Mac venv has them installed, so run the commands above on the Mac and share any failure output.

Start the backend in Terminal 1:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Start Streamlit in Terminal 2:

```bash
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`.

## Migration and recovery

FastAPI startup runs the legacy-dataset migration automatically. Confirm the registry at `GET http://127.0.0.1:8000/datasets`, or run it manually:

```bash
source .venv/bin/activate
python scripts/migrate_legacy_datasets.py
```

If IPL is absent from the dataset history, use **Import another Cricsheet dataset** and upload the original IPL JSON ZIP. Give it a clear name such as `IPL historical`. It will be appended as a new version; the current SA20 snapshot will not be replaced.

## Re-index the ICC Playing Conditions PDF

The old index was flattened and reported `page N/A`. In the sidebar:

1. Select **All Cricket** for a general rulebook, or the matching dataset if it is competition-specific.
2. Tick **Re-index an already uploaded file**.
3. Upload `yyt7m8uh9c1uehrbvuwb.pdf` again.
4. Confirm that the ingestion response reports a non-zero page count.

The new chunks are embedded and stored first; only after the new index succeeds is the previous document version removed. Other documents and chat history are retained.

## Validation questions

**SQL / analytics**

1. `How many matches are in the dataset?`
2. `Who scored the most runs?`
3. `Compare the top five run scorers.`
4. `Which bowler took the most wickets?`
5. `Which team won the most matches?`
6. `Who scored the most runs in IPL?` (should resolve to the IPL dataset if present)
7. `What can you do?` (must not generate SQL)
8. `What about the previous dataset?` (should select the previous retained import)

**RAG / documents**

1. `What are the rules regarding a no-ball?`
2. `Explain the distinction between a wide and a no-ball.`
3. `What happens when a batter is dismissed through a run-out?`
4. `Which page and clause support that?`

A RAG answer should cite filename, page and section. If evidence is absent, it should say so rather than fill the gap from model memory.

## Logs

```bash
tail -f logs/app.log
tail -f logs/sql.log
tail -f logs/rag.log
tail -f logs/errors.log
```

## Limitations

- This is a local Cricket assistant, not a universal multi-workspace product.
- The original IPL rows cannot be recovered from an overwritten SA20 database unless a pre-overwrite backup or original IPL ZIP exists.
- Old RAG vectors without page provenance require re-indexing to gain page citations.
- Dataset-specific document scope is now supported for PDF/document RAG. User-uploaded tabular files are still registered as Cricket SQL tables separately from Cricsheet dataset snapshots.
- Quick Mode prioritizes latency. Deep Mode uses a larger retrieval/evidence budget and optional thinking; it is not yet a fully iterative autonomous agent.
- All processing is local; first-time Docling model asset downloads require internet, but no paid API is used.
