# Cricket AI V1.1.1 — syntax-corrected overlay

This overlay fixes the malformed newline/string literals in the previous V1.1 ZIP and reformats the replaced Python modules consistently. It also keeps the cricket-only design, persistent SQLite chat history, SQL logging and Cricsheet wicket fields.

## What was fixed

- All newline joins now use escaped `\n` inside valid Python string literals.
- Multiline schema prompts and SQL log messages use valid adjacent/f-strings.
- The affected backend modules are formatted with four-space indentation.
- SQLite persistence functions use explicit SQL column names for chat messages.
- The frontend uses Streamlit's current `width="stretch"` argument.
- SQL results are returned to the final LLM synthesis prompt as evidence rows.

## Files included

The ZIP is a replacement overlay. Copy its `backend/` and `frontend/` directories over the existing project. It intentionally does not contain `.env`, `.venv`, data, DuckDB files, Qdrant files, Ollama models or uploaded source files.

## Install overlay

From the project root:

```bash
cd ~/Downloads/universal-ai-assistant

mkdir -p backup-v1.1.1
cp -R backend frontend .env backup-v1.1.1/

mkdir -p /tmp/cricket-ai-v1.1.1
unzip -o ~/Downloads/cricket-ai-chatbot-v1.1.1-fixed.zip -d /tmp/cricket-ai-v1.1.1

cp -R /tmp/cricket-ai-v1.1.1/cricket-ai-chatbot-v1.1.1/backend/. backend/
cp -R /tmp/cricket-ai-v1.1.1/cricket-ai-chatbot-v1.1.1/frontend/. frontend/
```

Do not replace `.env`. Update `APP_NAME` to `Cricket AI Chatbot` and set `LLM_NUM_CTX=4096` if you have not already done so.

## Validate before starting Uvicorn

```bash
source .venv/bin/activate
python -m compileall -q backend frontend
```

A successful compile produces no output and exits with status 0.

## Start services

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

## Data safety

The overlay does not delete or replace `data/metadata.sqlite3`, the DuckDB catalog, Qdrant storage, or uploaded originals. SQLite startup creates the conversation tables if missing. The updated Cricsheet importer adds `wicket_kinds_json`, `wickets_json`, `wicket_count`, and `bowler_wickets`; re-import the same Cricsheet ZIP only after taking a backup if you want those fields in the existing DuckDB catalog.

## Notes

- Quick Mode uses non-thinking inference. Deep Mode uses thinking inference for final synthesis.
- The code passes recent conversation history to SQL generation and synthesis, bounded by the configured history limits.
- All conversation messages are stored in SQLite. The LLM receives a bounded history window rather than an unlimited transcript.
- Do not expose the local API publicly without authentication and security hardening.
