# Cricket AI V1.2.4 — format-aware RAG and cricket SQL semantics

This is a replacement overlay for the existing Cricket AI V1.2.3 project. It updates the
backend, frontend, tests and migration utilities. It does **not** include your `.env`, `.venv`,
Ollama models, Docker/Qdrant volume, SQLite database, DuckDB data, uploaded originals or logs.

## What this revision fixes

### 1. Format-aware document retrieval

- Every document has a `format_scope`: `ALL_FORMATS`, `TEST`, `ODI` or `T20`.
- New uploads default to **Auto-detect from filename**. Names containing `ODI`, `One-Day`,
  `T20`, `T20I` or `Test` are assigned the corresponding format. Ambiguous documents default
  to `ALL_FORMATS`.
- Users can explicitly override the inferred value in the upload form.
- A T20-only document cannot be retrieved as ODI evidence, and vice versa.
- A format-specific query searches matching-format documents plus global `ALL_FORMATS`
  documents. A format comparison searches each requested format independently.
- If evidence is missing for one side of a comparison, the answer must say that the comparison
  is incomplete rather than borrowing passages from the other format.
- If no format is stated and retrieved evidence is format-specific, the answer must identify
  that format instead of presenting the condition as universal.

### 2. Existing document metadata migration

At first startup after installing this overlay, SQLite runs a one-time migration over existing
records whose `format_scope` is `ALL_FORMATS` (or blank). It infers a format from the filename
and updates both the `documents` and `chunks` tables. A migration marker prevents the inference
from running again and overwriting later user choices.

This does not re-run Docling, create new embeddings, or re-index vectors. Retrieval uses SQLite
as the source of truth for document eligibility and passes the eligible document IDs to Qdrant.
That means existing Qdrant points can be searched safely even if their old payload did not
contain a `format_scope` field. FTS retrieval uses the migrated SQLite chunk scope.

For documents with ambiguous filenames, use the uploader's explicit format selector. If a
previous upload was incorrectly marked `ALL_FORMATS` and its filename does not identify the
format, delete that document and upload it again with the correct format scope.

### 3. Standard overs questions do not use SQL

Questions about the scheduled overs per side (for example, “How many overs are there in T20
and ODI?”) are routed away from NL2SQL. The standard answer is 20 overs per side for T20/T20I
and 50 overs per side for ODI, with an interruption/revised-overs caveat.

Questions about actual overs bowled by a named bowler remain statistical questions and are
not captured by this shortcut.

### 4. Cricket SQL semantic guardrails

The existing deterministic templates and validator retain these rules:

- Team victories group match rows by `matches.winner`, never `competition`.
- Match counts do not join delivery rows unless using `COUNT(DISTINCT match_id)`.
- Individual batter runs use `SUM(batter_runs)` and include wicket deliveries.
- Balls faced use the normalized `balls_faced` field, not `COUNT(*)`.
- Strike rate is runs per 100 balls.
- Bowler wickets use `SUM(bowler_wickets)`, which excludes non-bowler-credited dismissals.
- Standard format overs are not inferred by averaging delivery data.

### 5. Qdrant index initialization

The collection and required payload indexes are initialized at API startup and cached for the
life of the process. Retrieval and document upserts no longer attempt to create payload indexes
on every request or every embedding batch. A payload-index creation failure is logged once;
filters remain correct, though searches may be slower until the index is repaired.

### 6. Better retrieval diagnostics

`rag.log` records each per-format retrieval pass, including requested format, dataset scope and
hit count. The hybrid retrieval log records eligible document count, dense/lexical hits and the
ranked source page/section/format. This makes it easier to see whether a T20 result was excluded
from an ODI query and whether each side of a comparison had evidence.

## Important defaults

- Dataset query scope: **All imported datasets** (`all`).
- Document knowledge scope: **All Cricket** (`dataset_scope=all`).
- Document format scope: **Auto-detect from filename**, falling back to `ALL_FORMATS` when the
  filename is ambiguous.
- Existing `.env` values are preserved. `RAG_MIN_SCORE` defaults to `0.075` in application
  settings; add `RAG_MIN_SCORE=0.075` to `.env` only if you want to make it explicit.

## Installation on macOS

1. Stop FastAPI and Streamlit with `Ctrl+C`. Leave Docker Desktop, Qdrant and Ollama running.
2. Back up the code and metadata before updating:

```bash
cd ~/Downloads/universal-ai-assistant
mkdir -p backup-v1.2.4
cp -R backend frontend tests scripts .env backup-v1.2.4/
cp data/metadata.sqlite3 backup-v1.2.4/metadata.sqlite3 2>/dev/null || true
```

3. Download `cricket-ai-v1.2.4-overlay.zip` into `~/Downloads`, then extract it:

```bash
mkdir -p /tmp/cricket-ai-v1.2.4
unzip -o ~/Downloads/cricket-ai-v1.2.4-overlay.zip -d /tmp/cricket-ai-v1.2.4
```

4. Copy the replacement folders into the project:

```bash
cp -R /tmp/cricket-ai-v1.2.4/cricket-ai-v1.2.4/backend/. backend/
cp -R /tmp/cricket-ai-v1.2.4/cricket-ai-v1.2.4/frontend/. frontend/
cp -R /tmp/cricket-ai-v1.2.4/cricket-ai-v1.2.4/tests/. tests/
cp -R /tmp/cricket-ai-v1.2.4/cricket-ai-v1.2.4/scripts/. scripts/
```

5. Do **not** replace `.env`, `.venv`, `data/`, your Qdrant volume or Ollama models. The new
   `backend/db.py` applies the additive metadata migration at startup.

6. Validate the code before starting the services:

```bash
source .venv/bin/activate
python -m compileall -q backend frontend scripts tests
pytest -q
```

7. Start FastAPI in Terminal 1:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

8. Start Streamlit in Terminal 2:

```bash
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

## Recommended validation questions

Run these after startup:

1. `What are the rules regarding a no-ball in ODI?`
2. `What are the rules regarding a no-ball in T20?`
3. `Any rule that is different in T20 than ODI cricket?`
4. `How many overs are there in T20 and how many in ODI?`
5. `How many overs did Bumrah bowl in T20?` — this must remain a SQL/statistics query, not receive
   the standard 20-over answer.
6. `Which team won the most matches?`
7. `Compare the top five run scorers.`

Expected behaviour:
- ODI-only questions must not cite T20-only documents.
- T20-only questions must not cite ODI-only documents.
- Cross-format comparisons must retrieve the two formats separately and report missing evidence.
- The standard-overs question must not produce a SQL query or join `matches` to `deliveries`.
- A question about a named bowler's overs remains SQL.

## Log monitoring

```bash
tail -f logs/app.log
tail -f logs/sql.log
tail -f logs/rag.log
tail -f logs/errors.log
```

Look for `RAG_FORMAT_RETRIEVAL` to see the per-format retrieval counts and `QDRANT_SCHEMA_READY`
to confirm that indexes were handled at startup rather than on each search.

## Scope and limitations

- `ALL_FORMATS` is a user-declared global scope. Only use it for general cricket laws or content
  genuinely applicable across formats. Format-specific playing conditions must be assigned ODI,
  T20 or Test.
- Filename auto-detection is a convenience, not a perfect classifier. Ambiguous names default to
  `ALL_FORMATS`; use the explicit selector for those files.
- The standard 20/50-over shortcut answers the normal scheduled innings allocation. Actual
  match allocations can be reduced by interruptions or competition-specific conditions.
- This overlay does not re-import Cricsheet data, delete documents, delete datasets, or rebuild
  existing vectors. It only migrates document format metadata and updates application logic.
