# Changes made in this chat

This note records the implementation and verification work in the current Cricket AI improvement chat. It is a summary of repository changes, not a replacement for the source code or Git history.

## LLM-first answering and query reliability

- Added an LLM tool planner as the normal orchestration path. It sees the live schema, imported competition/team inventory, indexed-document catalogue, and recent executed evidence, and selects SQL, document retrieval, clarification, or general response.
- Kept SQL read-only and guarded it with AST validation, registered-table checks, blocked-function checks, dataset scoping, row limits, timeouts, and cricket metric checks.
- Added one repair attempt for tool-planned SQL failures. The repair prompt receives the validator/database error and previous SQL; the system returns a limitation response if the retry cannot produce verified evidence.
- Added checks for batting and bowling field roles: batting totals use `batter`/`batter_runs`; wicket totals and rankings use `bowler`/`bowler_wickets`; delivery-based match counts use distinct match IDs.
- Rejects an aggregate expression inside `GROUP BY` before DuckDB execution and treats NULL-only aggregate output as missing evidence.
- Improved deterministic results for player totals and NULL aggregates so a missing player match is not rendered as a table containing an em dash.
- The tool planner now receives player name resolutions from the existing alias/catalogue resolver. It sees the source scorecard label, such as `HH Pandya`, while statistics still come from imported delivery rows.
- Added compact semantic summaries to recent conversation evidence (route, metric, entity, competition/season, result columns and sample) and handled a short competition reply after a clarification.
- Strengthened planner context to distinguish batting from bowling and avoid requiring a season for a well-defined all-record statistic.

## Cricsheet data and provenance

- Extended imported match rows to retain Cricsheet event match number, event stage, and raw event metadata.
- Added an additive local backfill utility for existing archives. It supports a preview mode and an explicit `--apply` mode.
- Added dataset provenance fields for source URL, licence, retrieval time, and ingestion version; archive checksums and fingerprints support duplicate detection and auditability.
- Added a data-catalogue guide describing local-only snapshots, recommended staged imports, official reference documents, and storage requirements.
- The existing local IPL, SA20 and newly imported BBL snapshots were visible in the user’s screenshots. The screenshots show BBL added with 662 matches and 153,250 deliveries; totals became 2,035 matches and 478,002 deliveries. No new remote data or model was downloaded in this work.

## Streamlit import workflow

- Fixed the import form’s post-success state mutation. The former flow changed the text-input widget’s session-state key after instantiating it, which caused Streamlit to show an error even though the backend import had completed.
- Import feedback is now queued in a separate key and the input widget keys rotate after success, clearing the form safely on rerun while keeping the success notice visible.

## Evaluation and tests

- Added a tool-planner evaluation harness that derives cases from the currently imported catalogue rather than adding question-to-answer rules to runtime routing.
- Added regression coverage for planner SQL, resolved scorecard labels, invalid metric grouping, malformed aggregates, and SQL repair.
- Verification: `python -m compileall -q backend frontend scripts tests evaluation` and `git diff --check` succeeded; `pytest -q` passed **144 tests**.
- Direct local-data checks returned 2,144 total matches, 2,964 IPL batting runs for scorecard label `HH Pandya`, and 190 IPL bowler-credited wickets for `JJ Bumrah`. The 2,144 total includes the 109-match MLC snapshot now present in the local registry; the screenshots were taken before that snapshot was imported and showed 2,035.
- Live Ollama checks confirmed the LLM planner route for match counts, Hardik Pandya's batting total, a bowler wicket ranking, and the “IPL” follow-up after a clarification. A full FastAPI `/health` plus `/chat` request returned HTTP 200 and answered the BBL count (662) through `llm_tool_planner`; the temporary API server and its uniquely created test conversation were stopped/removed after the check.
- Ollama (`qwen3.5:4b`, `nomic-embed-text:v1.5`) and Qdrant were healthy; the Qdrant collection held 893 vectors for 893 indexed chunks. A live RAG smoke check retrieved/cited ODI passages, but a general LBW query fell back to extracts from review/WICKET interpretation clauses rather than the core dismissal criteria. Retrieval focus remains an improvement area.

## Main areas touched

- Planner and orchestration: `backend/query/tool_planner.py`, `backend/agents/graph.py`, `backend/query/models.py`
- SQL safety/execution: `backend/services/nl2sql.py`, `backend/query/answer.py`, and planner tests
- Importing/catalogue: `backend/domains/cricket/ingest_cricsheet.py`, `backend/services/dataset_store.py`, `backend/db.py`, and `scripts/backfill_cricsheet_event_metadata.py`
- UI and documentation: `frontend/app.py`, `docs/DATA_CATALOG.md`, and this document

