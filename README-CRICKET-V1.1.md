# Cricket AI Chatbot V1.1 — replacement overlay

This is a cricket-specific simplification of the earlier Universal AI Assistant starter. It removes workspace selection/creation from the UI and fixes the active domain to `cricket`. It retains your existing `data/` directory, DuckDB database, Qdrant collection and uploaded documents.

## Replace files

From `~/Downloads/universal-ai-assistant`, extract this ZIP somewhere temporary, then copy the included `backend/` and `frontend/` folders over the existing folders, allowing overwrite. Also replace `.env.example` if desired, but **do not overwrite your `.env`**. The app's settings still read your existing `.env`; update `APP_NAME`, `LLM_NUM_CTX=4096`, and optionally `LLM_THINK_QUICK=false` manually.

The overlay intentionally does not include `data/`, `.venv/`, Docker volumes, or your `.env`.

## Start

Terminal 1:
```bash
cd ~/Downloads/universal-ai-assistant
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2:
```bash
cd ~/Downloads/universal-ai-assistant
source .venv/bin/activate
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

## Persistence

SQLite migrations add `conversations` and `chat_messages` tables to the existing `data/metadata.sqlite3`; existing documents, chunks and table catalog are retained. Chats survive Streamlit refreshes and backend restarts. Conversation history is stored in full. For each inference, the backend passes recent chat history bounded by `MAX_HISTORY_MESSAGES` and `MAX_HISTORY_CHARS` to respect the local model context window.

## Logs

Logs are written to `logs/app.log` and `logs/sql.log` with rotation. SQL generation and execution are also printed in the backend terminal. `sql.log` contains generated SQL and execution duration/row count.

## Data / ingestion

The app lists all documents previously registered in SQLite for the `cricket` workspace. New PDFs/DOCX/PPTX/etc. are uploaded through the frontend. No cricket reference documents are bundled or silently downloaded. Cricsheet match data is separately imported through the Cricsheet ZIP uploader. The previously imported DuckDB catalog remains usable until you re-import.

## Important: re-import Cricsheet once

The updated importer preserves every wicket entry and adds `wicket_kinds_json`, `wickets_json`, `wicket_count`, and `bowler_wickets`. Re-import the same Cricsheet ZIP using the sidebar after installing the overlay to create these new columns. This replaces only the `matches` and `deliveries` tables in the cricket DuckDB catalog; take a backup first if you have manually modified them.

Correct batting aggregation uses `SUM(batter_runs)`, not `SUM(total_runs)`. Team totals use `SUM(total_runs)`. Bowler wickets use `SUM(bowler_wickets)` where present, or a dismissal-kind filter for older imports.

## SQL result reasoning

The SQL result rows are explicitly included in the synthesis prompt. The model may calculate from returned rows, but is instructed not to invent missing values or claim broader coverage than the imported dataset supports.

## Limitations

- This remains a local, single-user application. Do not expose it publicly without authentication and additional hardening.
- Full conversation history is persisted, but only a bounded portion is sent to the LLM for each request; no finite context model can process arbitrarily long chats verbatim.
- Quick Mode uses non-thinking inference to reduce latency. Deep Mode is a deeper answer synthesis path, not a large multi-agent workflow yet.
- The cricket SQL semantics are explicit but not a substitute for validating each statistic and dataset scope.
