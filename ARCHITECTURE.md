# Architecture and data flow

## Ingestion

1. FastAPI accepts a file into a workspace's `originals/` folder.
2. The detector dispatches tabular files to DuckDB ingestion, and documents to text/Docling extraction.
3. Tabular ingestion creates one or more named DuckDB tables and records column metadata/sample rows in SQLite.
4. Document ingestion converts to Markdown, chunks by heading/paragraph, embeds with Ollama, stores vectors/payloads in Qdrant, and stores lexical chunks in SQLite FTS5.

## Query flow

1. LangGraph enters an `analyze` node and asks the local model to choose `sql`, `rag`, or `hybrid`.
2. Quick mode performs the selected retrieval/execution once.
3. Deep mode asks the local model for up to `DEEP_MAX_TASKS` focused subtasks and executes each through the same tools.
4. SQL is parsed with SQLGlot, checked against the registered table catalogue, executed through a read-only DuckDB connection with external access disabled, and interrupted after `SQL_TIMEOUT_SECONDS`.
5. Dense Qdrant hits and lexical SQLite FTS5 hits are combined with Reciprocal Rank Fusion.
6. The local model synthesizes a source-grounded response and includes document filenames in citations.

## Isolation boundaries

- Each workspace has its own DuckDB file and its own workspace ID in Qdrant payloads.
- SQLite tracks workspaces, documents, chunks and table schemas.
- Uploaded originals are kept separately from extracted/indexed representations.
- Only loopback addresses are used by default. Do not expose the development server publicly without adding authentication, authorization, request limits and security review.

## V1 limitations

- PDF/DOCX/PPTX tables are represented as Markdown in RAG; arbitrary table-to-relational-schema extraction still needs human review.
- The current Streamlit session sends up to the last 8 messages to resolve follow-ups. Conversation history is not persisted across browser sessions or separate clients.
- Page/slide references from Docling are not fully mapped yet, so citations use filenames and show page as unavailable where no reliable page marker exists.
- Retrieval uses dense + lexical RRF, without a cross-encoder reranker in V1.
