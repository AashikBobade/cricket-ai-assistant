# Cricket AI V1.2.3 — scope defaults, Qdrant filter fix and deletion

This is an overlay for an existing Cricket AI V1.2.2 installation. It does not replace
`.env`, `.venv`, DuckDB files, SQLite metadata, Qdrant storage, Ollama models or uploads.

## Changes

1. Query dataset scope defaults to **All imported datasets** in the UI and API. A user can
   explicitly select one dataset. Natural-language references such as “previous dataset”
   and “latest dataset” continue to resolve to those specific imports.
2. Document upload scope defaults to **All Cricket**. Retrieval with query scope `all`
   searches all uploaded documents. When a specific dataset is selected, retrieval includes
   global documents plus documents scoped to that dataset.
3. Fixed Qdrant's missing-payload condition: use `models.IsEmptyCondition`, not a
   `FieldCondition` with an `is_empty` argument.
4. Added `DELETE /documents/{document_id}`. It deletes that document's Qdrant vectors,
   SQLite chunks, FTS5 rows, document metadata, stored original file, uploaded DuckDB tables
   (for tabular uploads), table catalogue rows and persisted citation payloads.
5. Added `DELETE /datasets/{dataset_id}`. It removes that dataset's rows from
   `matches_all`/`deliveries_all`, removes documents explicitly scoped to that dataset from
   Qdrant and SQLite, removes the dataset registry row and deletes the managed Cricsheet ZIP.
   Global (`All Cricket`) documents and chat transcript text are retained.
6. Added document ownership to the uploaded-table catalogue so tabular files can be fully
   removed without touching other uploads.
7. Moved force re-indexing to an advanced maintenance control. New files are always indexed
   on first upload. Re-index is only for an exact duplicate file when refreshing extraction,
   chunking, embeddings, provenance or repairing an existing index.

## Knowledge graph clarification

This project does not currently run a separate graph database or knowledge-graph layer
(there is no Neo4j/graph store). The active document knowledge index consists of Qdrant
vectors plus SQLite `chunks`/`chunks_fts` and document metadata. The deletion endpoints remove
those actual stores. If a graph database is introduced later, it should use `document_id` and
`dataset_id` as ownership keys and be added to the same deletion service.

## Install overlay

Stop FastAPI and Streamlit first. Keep Docker and Ollama running.

```bash
cd ~/Downloads/universal-ai-assistant
mkdir -p backup-v1.2.3
cp -R backend frontend tests .env backup-v1.2.3/
mkdir -p /tmp/cricket-ai-v1.2.3
unzip -o ~/Downloads/cricket-ai-v1.2.3-overlay.zip -d /tmp/cricket-ai-v1.2.3
```

Then copy the overlay contents into the matching project folders. Use the commands in the
chat response; do not replace `.env`, `.venv`, or `data/`.

## Validate

```bash
source .venv/bin/activate
python -m compileall -q backend frontend tests
pytest -q tests/test_v1_2_logic.py
```

The Qdrant scope-filter test requires the installed `qdrant-client`. The user's Mac also
needs the existing DuckDB/SQLGlot dependencies for the SQL tests.

## Re-indexing explanation

Re-indexing is not needed for new files. First-time uploads always run extraction, chunking,
embedding and Qdrant upserts. The maintenance checkbox bypasses the duplicate-file shortcut
and rebuilds the index for an already known identical file. This remains useful after parser,
chunker or embedding changes and for repairing a partial index.
