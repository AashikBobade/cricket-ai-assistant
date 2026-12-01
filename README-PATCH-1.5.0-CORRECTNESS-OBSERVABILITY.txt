CRICKET AI v1.5.0 — CORRECTNESS & OBSERVABILITY OVERLAY
=======================================================

PURPOSE
-------
This overlay addresses the end-to-end failures observed during manual testing:
- Competition names and team inventories are read from imported dataset metadata
  and the matches catalogue, not enumerated in planner/compiler code.
- Historical team aliases are namespaced by competition; IPL aliases cannot
  silently normalize another competition's teams.
- SQL answer labels are rendered from the structured plan and executed result.
- Follow-up scope is retained across intervening general/player-identity turns.
- Player identity aliases are explicitly separated from DuckDB match statistics.
  Rohit Sharma's "Hitman" nickname carries references to the BCCI profile and
  Mumbai Indians feature stored in the local registry; those references are not
  fetched live during an answer.
- Selected high-risk RAG answers use exact-clause evidence rendering and
  citation/numeric validation. Missing evidence results in a conservative response.
- Backend/API/planner/SQL/RAG/LLM loggers are consolidated into one rotating,
  structured JSON Lines file with request and conversation correlation IDs.

APPLY
-----
1. Stop the backend server (Ctrl-C). Stop the frontend too if it is currently
   running; the frontend source itself is not changed by this overlay.
2. From the project directory, make a backup and extract the overlay:

   cd ~/Downloads/universal-ai-assistant
   BACKUP=".backup-v1.5.0-$(date +%Y%m%d-%H%M%S)"
   mkdir -p "$BACKUP"
   cp -a backend tests "$BACKUP"/
   unzip -o ~/Downloads/cricket-ai-v1.5.0-correctness-observability-overlay.zip

3. Activate the existing virtual environment and run static/unit checks:

   source .venv/bin/activate
   python -m compileall -q backend frontend scripts tests evaluation
   python -m pytest -q
   python evaluation/runner.py
   python evaluation/run_sql_fixture.py
   python scripts/validate_live_catalog.py

4. Start local dependencies and run the live RAG retrieval evaluation:

   open -a Ollama
   docker compose up -d
   python evaluation/run_rag_eval.py --top-k 8

5. Restart the backend and frontend using the project's normal start commands.
   No PDF re-ingestion or Qdrant re-index is required by this code-only patch.

LOGGING
-------
New backend events go to:

   logs/cricket-ai.log

This is JSON Lines, rotates at 10 MB and retains five rotated files. Console
output stays human-readable. Previous app.log/sql.log/rag.log files are not
removed; they remain historical files and are not the new live source of truth.

Useful commands:

   tail -f logs/cricket-ai.log
   python scripts/show_request_trace.py --latest
   python scripts/show_request_trace.py <request-uuid>

The unified file consolidates in-process backend/API, planner, SQL, RAG, dataset,
entity and LLM logging. A separately running Streamlit process can still emit its
own framework diagnostics to its terminal; this patch does not redirect every
external process's stdout/stderr into the backend log.

VALIDATION NOTES
----------------
The overlay includes regression tests for competition discovery, dynamic team
catalogue lookup, scoped aliases, SA20 labels, follow-up context, identity
provenance, RAG numeric validation and Quick/Deep shared correctness logic.
The 250-case planning benchmark tests plans, not final answer correctness. The
SQL fixture, live catalogue validator and Ollama/Qdrant RAG evaluation must be
run in the project's own .venv and local services. A passing retrieval recall
score is not a substitute for checking the final answer and citations.
