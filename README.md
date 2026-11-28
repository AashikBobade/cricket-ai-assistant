# Cricket AI V1.2.3 — scope defaults, RAG filter fix and deletion

This is a **replacement overlay** for the existing Cricket AI V1.2.2 installation. It preserves
`.env`, `.venv`, Ollama models, Docker/Qdrant storage, SQLite metadata, DuckDB data, uploaded
files and existing conversations.

## Main corrections

### Scope defaults
- Query dataset scope defaults to **All imported datasets** in the UI and API.
- A user can explicitly choose one imported dataset from the sidebar.
- Natural-language references such as “previous dataset” and “latest dataset” still resolve
  to a specific import when the user asks for them.
- New document uploads default to **All Cricket**.
- RAG under the default `all` query scope searches all uploaded documents. If the user selects
  one dataset, retrieval includes global documents plus documents scoped to that dataset.

### Qdrant retrieval fix
- Replaced the invalid `FieldCondition(is_empty=...)` construction with Qdrant's
  `models.IsEmptyCondition(is_empty=models.PayloadField(...))`.
- This handles legacy vector points with no `dataset_scope` payload and fixes the retrieval
  validation error seen when the selected query scope was a dataset ID.

### Deletion
- `DELETE /documents/{document_id}` removes the document's Qdrant vectors, SQLite chunks,
  FTS5 records, document metadata, managed original file, related tabular DuckDB tables and
  table-catalogue records. Saved chat source payloads referencing that document are pruned;
  the conversation text itself is retained.
- `DELETE /datasets/{dataset_id}` removes the dataset's rows from `matches_all` and
  `deliveries_all`, documents specifically scoped to that dataset (including their vectors,
  chunks and original files), the dataset registry record and its managed Cricsheet ZIP.
- Global **All Cricket** documents are not deleted when a dataset is deleted.
- Deleting an auto-migrated legacy dataset creates a tombstone so startup migration does not
  silently re-import that deleted legacy snapshot.
- The frontend includes explicit confirmation controls for permanent dataset/document deletion.

### Upload and re-index behaviour
- A new file is always processed automatically: extraction, chunking, embedding and indexing.
- The re-index checkbox is now under **Advanced document maintenance**.
- It only bypasses the duplicate-file shortcut for an identical file already indexed in the
  same document scope. This is useful after changing parser/chunking/embedding settings,
  refreshing provenance, or repairing an incomplete index. It is not needed for ordinary new
  uploads.
- Identical file bytes uploaded into a different document scope create a separate scoped
  document instance rather than silently reusing the wrong scope's record.

## Knowledge-graph clarification

The current application does **not** implement a separate knowledge-graph database or graph
layer (for example, Neo4j). Its active document knowledge stores are Qdrant vectors and SQLite
`chunks`/`chunks_fts` plus document metadata. The delete operations remove those real stores.
If a graph database is added later, it should use `document_id` and `dataset_id` as ownership
keys and be integrated into these deletion services.

## Installation on macOS

Stop FastAPI and Streamlit with `Ctrl+C`. Leave Docker Desktop, Qdrant and Ollama running.

```bash
cd ~/Downloads/universal-ai-assistant
mkdir -p backup-v1.2.3
cp -R backend frontend tests .env backup-v1.2.3/
mkdir -p /tmp/cricket-ai-v1.2.3
unzip -o ~/Downloads/cricket-ai-v1.2.3-overlay.zip -d /tmp/cricket-ai-v1.2.3
```

Copy the overlay into the matching project folders:

```bash
cp -R /tmp/cricket-ai-v1.2.3/cricket-ai-v1.2.3/backend/. backend/
cp -R /tmp/cricket-ai-v1.2.3/cricket-ai-v1.2.3/frontend/. frontend/
cp -R /tmp/cricket-ai-v1.2.3/cricket-ai-v1.2.3/tests/. tests/
```

**Do not replace `.env`, `.venv` or `data/`.** The overlay does not contain them.

## Validate before starting

```bash
source .venv/bin/activate
python -m compileall -q backend frontend tests
pytest -q tests/test_v1_2_logic.py
```

Then start the backend:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In another Terminal:

```bash
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

## Log files

```bash
tail -f logs/app.log
tail -f logs/sql.log
tail -f logs/rag.log
tail -f logs/errors.log
```

## Important deletion semantics

- Deleting a **dataset** also deletes documents uploaded with that dataset's specific scope.
  It does not delete documents marked **All Cricket**.
- Deleting a **document** removes only that document's vectors/chunks/files/tables.
- Existing chat messages remain as conversation history. Source payloads for a deleted document
  are removed so the deleted document is no longer retrievable or cited as a stored source.
- These operations are local and permanent. Make a backup before deleting data.
