"""Cricket AI Streamlit interface — chat-first layout with separate data workspaces."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import requests
import streamlit as st

if __package__:
    # Package-style imports are used by tests and other Python callers.
    from .dataset_import_state import EPOCH_KEY, FEEDBACK_KEY, import_widget_keys, queue_import_success
else:
    # `streamlit run frontend/app.py` puts the frontend directory on sys.path.
    from dataset_import_state import EPOCH_KEY, FEEDBACK_KEY, import_widget_keys, queue_import_success

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = (10, 900)
DOCUMENT_TYPES = [
    "pdf", "docx", "pptx", "html", "htm", "md", "txt", "rst", "odt",
    "csv", "tsv", "xlsx", "xlsm", "json", "jsonl", "ndjson", "parquet",
]

st.set_page_config(
    page_title="Cricket AI",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --cricket-bg: #0b1020;
        --cricket-panel: #111a2e;
        --cricket-panel-soft: #16223a;
        --cricket-border: rgba(148, 163, 184, .16);
        --cricket-muted: #98a7bd;
        --cricket-accent: #62d7b4;
        --cricket-accent-soft: rgba(98, 215, 180, .13);
    }
    [data-testid="stAppViewContainer"] { background: var(--cricket-bg); }
    [data-testid="stHeader"] { background: rgba(11, 16, 32, .86); }
    [data-testid="stSidebar"] {
        background: #0e1729;
        border-right: 1px solid var(--cricket-border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--cricket-muted); }
    [data-testid="stSidebar"] .stButton > button {
        width: 100%; text-align: left; border-radius: 12px;
        min-height: 2.65rem; border: 1px solid transparent;
        justify-content: flex-start; padding-left: .85rem;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--cricket-accent-soft); color: #d9fff3;
        border: 1px solid rgba(98, 215, 180, .48);
        box-shadow: inset 3px 0 0 var(--cricket-accent);
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background: transparent; color: #cad5e5;
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background: rgba(148, 163, 184, .10); border-color: var(--cricket-border);
    }
    .block-container { max-width: 1260px; padding-top: 1.35rem; padding-bottom: 4.2rem; }
    h1, h2, h3 { letter-spacing: -.025em; }
    .app-eyebrow {
        color: var(--cricket-accent); font-size: .76rem; font-weight: 750;
        letter-spacing: .13em; text-transform: uppercase; margin-bottom: .25rem;
    }
    .app-subtitle { color: var(--cricket-muted); font-size: .96rem; margin-top: -.4rem; }
    .workspace-note {
        color: var(--cricket-muted); font-size: .86rem; padding: .65rem .85rem;
        background: rgba(22, 34, 58, .65); border: 1px solid var(--cricket-border);
        border-radius: 12px; margin: .35rem 0 1rem 0;
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid var(--cricket-border); border-radius: 16px;
        padding: 1rem 1.1rem; background: rgba(17, 26, 46, .72);
        margin-bottom: .85rem;
    }
    /* Compact, floating composer: remove Streamlit's full-width bottom tray. */
    [data-testid="stBottom"] {
        background: transparent !important; background-color: transparent !important;
        border: 0 !important; box-shadow: none !important;
        padding-top: 0 !important;
    }
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: transparent !important; background-color: transparent !important;
        box-shadow: none !important; border: 0 !important;
    }
    [data-testid="stBottomBlockContainer"] {
        padding-top: .2rem !important; padding-bottom: .55rem !important;
    }
    div[data-testid="stChatInput"] {
        background: transparent !important; background-color: transparent !important;
        border: 0 !important; box-shadow: none !important; padding: 0 !important;
        margin: 0 auto !important;
    }
    div[data-testid="stChatInput"] > div,
    div[data-testid="stChatInput"] form {
        background: #111a2e !important;
        border: 1px solid rgba(148, 163, 184, .24) !important;
        border-radius: 13px !important; box-shadow: 0 8px 24px rgba(0, 0, 0, .16) !important;
        min-height: 3rem !important; padding: .22rem .42rem !important;
    }
    div[data-testid="stChatInput"] textarea {
        min-height: 2.25rem !important; height: 2.25rem !important;
        max-height: 5.5rem !important; padding: .43rem .65rem !important;
        line-height: 1.35 !important;
    }
    div[data-testid="stChatInput"] button {
        width: 2.2rem !important; height: 2.2rem !important;
        min-height: 2.2rem !important; border-radius: 9px !important;
        margin: .1rem .12rem !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(17, 26, 46, .75); border: 1px solid var(--cricket-border);
        border-radius: 14px; padding: .8rem 1rem;
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--cricket-border); border-radius: 12px;
        background: rgba(17, 26, 46, .38);
    }
    .stButton > button { border-radius: 11px; font-weight: 600; }
    .stButton > button[kind="primary"] {
        background: #2d9f82; border-color: #2d9f82; color: #071a16;
    }
    .stButton > button[kind="primary"]:hover {
        background: #43b997; border-color: #43b997; color: #071a16;
    }
    div[role="radiogroup"] { gap: .4rem; }
    div[role="radiogroup"] label {
        border: 1px solid var(--cricket-border); border-radius: 11px;
        padding: .4rem .75rem; background: rgba(17, 26, 46, .7);
    }
    hr { border-color: var(--cricket-border); }
    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str, params: dict | None = None):
    response = requests.get(f"{API_URL}{path}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def api_post(path: str, **kwargs):
    response = requests.post(f"{API_URL}{path}", timeout=REQUEST_TIMEOUT, **kwargs)
    response.raise_for_status()
    return response.json()


def api_delete(path: str):
    response = requests.delete(f"{API_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def display_date(value: str | None) -> str:
    if not value:
        return "Unknown date"
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%d %b %Y")
    except ValueError:
        return value[:10]


def render_message(message: dict[str, Any]) -> None:
    role = message.get("role", "assistant")
    with st.chat_message(role):
        content = message.get("content", "")
        st.markdown(content or " ")

        sql = message.get("sql")
        if sql:
            with st.expander("Executed SQL", expanded=False):
                st.code(sql, language="sql")

        rows = message.get("rows") or []
        if rows:
            with st.expander(f"Query results · {len(rows):,} rows", expanded=False):
                st.dataframe(rows, width="stretch", hide_index=True)

        sources = message.get("sources") or []
        if sources:
            with st.expander(f"Sources · {len(sources)} passages", expanded=False):
                for index, source in enumerate(sources, start=1):
                    page = source.get("page_number")
                    page_label = f"page {page}" if page is not None else "page unavailable"
                    section = source.get("section") or "Section unavailable"
                    filename = source.get("filename", "Document")
                    source_format = source.get("format_scope", "ALL_FORMATS")
                    requested_format = source.get("requested_format", "ALL_FORMATS")
                    st.markdown(f"**{index}. {filename}** · {page_label}")
                    st.caption(
                        f"{section}  |  Document format: {source_format}  |  Retrieved for: {requested_format}"
                    )
                    excerpt = source.get("content", "")
                    if excerpt:
                        st.markdown(excerpt[:1800])
                    if index < len(sources):
                        st.divider()

        tasks = message.get("tasks") or []
        if tasks:
            with st.expander("Deep Mode checks", expanded=False):
                st.json(tasks)

        provenance = message.get("provenance")
        if provenance:
            with st.expander("Answer trace", expanded=False):
                st.json(provenance)

        for warning in message.get("warnings") or []:
            st.warning(warning)


def load_shell():
    return api_get("/conversations"), api_get("/documents"), api_get("/datasets")


def dataset_scope_choices(datasets: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    labels = ["All imported datasets"]
    values = ["all"]
    for item in datasets:
        labels.append(
            f"{item['dataset_name']} · {item['matches_count']:,} matches · {item['dataset_id'][:8]}"
        )
        values.append(item["dataset_id"])
    return labels, values


def render_chat_workspace(
    active_conversation: dict[str, Any],
    datasets: list[dict[str, Any]],
) -> None:
    st.markdown('<div class="app-eyebrow">Cricket analytics workspace</div>', unsafe_allow_html=True)
    st.title(active_conversation.get("title") or "New chat")
    st.markdown(
        '<div class="app-subtitle">Ask about match data, player performance, or rules in your indexed cricket documents.</div>',
        unsafe_allow_html=True,
    )

    mode_col, scope_col, context_col = st.columns([1.15, 2.0, 1.2], vertical_alignment="bottom")
    with mode_col:
        mode_label = st.radio(
            "Reasoning mode",
            options=["⚡ Quick", "🧠 Deep"],
            horizontal=True,
            label_visibility="visible",
            key="reasoning_mode_v130",
        )
        mode = "deep" if mode_label == "🧠 Deep" else "quick"
    with scope_col:
        labels, values = dataset_scope_choices(datasets)
        scope_key = "query_dataset_scope_v123"
        if st.session_state.get(scope_key) not in labels:
            st.session_state[scope_key] = labels[0]
        selected_label = st.selectbox(
            "Dataset scope",
            labels,
            key=scope_key,
        )
        dataset_scope = values[labels.index(selected_label)]
        st.session_state.dataset_scope = dataset_scope
    with context_col:
        st.markdown(
            '<div class="workspace-note">Local inference · Ollama · Qdrant</div>',
            unsafe_allow_html=True,
        )

    messages = active_conversation.get("messages", [])
    if not messages:
        st.write("")
        st.markdown("### Welcome to Cricket AI")
        st.caption("Start with a question or choose one of these examples.")
        suggestion_cols = st.columns(3)
        suggestions = [
            ("🏏 Batting", "Who scored the most runs?"),
            ("🎯 Bowling", "Which bowler took the most wickets?"),
            ("📘 Rules", "What are the rules regarding a no-ball?"),
        ]
        for column, (label, prompt) in zip(suggestion_cols, suggestions):
            with column:
                if st.button(label, key=f"suggest_{label}", width="stretch"):
                    st.session_state.pending_chat_question = prompt
                    st.rerun()
    else:
        for message in messages:
            render_message(message)

    typed_question = st.chat_input("Ask Cricket AI…")
    question = typed_question or st.session_state.pop("pending_chat_question", None)
    if question:
        with st.spinner("Checking cricket data and document evidence…"):
            try:
                api_post(
                    "/chat",
                    json={
                        "conversation_id": active_conversation["conversation_id"],
                        "question": question,
                        "mode": mode,
                        "dataset_scope": dataset_scope,
                    },
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Chat request failed: {exc}")


def render_knowledge_workspace(documents: list[dict[str, Any]], datasets: list[dict[str, Any]]) -> None:
    st.markdown('<div class="app-eyebrow">Reference library</div>', unsafe_allow_html=True)
    st.title("Knowledge base")
    st.caption("Upload cricket rulebooks, playing conditions, reports, and reference material. This workspace is separate from chat history.")

    ready_docs = [item for item in documents if item.get("status") == "ready"]
    total_chunks = sum(int(item.get("chunk_count") or 0) for item in ready_docs)
    metric_cols = st.columns(3)
    metric_cols[0].metric("Documents", len(documents))
    metric_cols[1].metric("Ready", len(ready_docs))
    metric_cols[2].metric("Indexed chunks", f"{total_chunks:,}")

    st.subheader("Add cricket documents")
    st.caption("First-time uploads are indexed automatically. Reindexing is only for maintenance or after changing the parsing/chunking/embedding pipeline.")
    scope_labels = ["All Cricket · global rules/reference"]
    scope_values = ["all"]
    for item in datasets:
        scope_labels.append(f"Only: {item['dataset_name']} · {item['dataset_id'][:8]}")
        scope_values.append(item["dataset_id"])

    settings_cols = st.columns(2)
    with settings_cols[0]:
        scope_key = "document_knowledge_scope_v123"
        if st.session_state.get(scope_key) not in scope_labels:
            st.session_state[scope_key] = scope_labels[0]
        selected_scope_label = st.selectbox("Knowledge scope", scope_labels, key=scope_key)
        document_scope = scope_values[scope_labels.index(selected_scope_label)]
    with settings_cols[1]:
        format_labels = {
            "Auto-detect from filename · recommended": "AUTO",
            "All formats / shared cricket laws": "ALL_FORMATS",
            "Test cricket": "TEST",
            "One Day International (ODI)": "ODI",
            "T20 / T20I": "T20",
        }
        format_key = "document_format_scope_v124"
        if st.session_state.get(format_key) not in format_labels:
            st.session_state[format_key] = next(iter(format_labels))
        selected_format = st.selectbox(
            "Playing-conditions format",
            list(format_labels.keys()),
            key=format_key,
            help="An ODI-specific document is never used as T20 evidence, and vice versa. Shared cricket laws can be marked All formats.",
        )
        document_format_scope = format_labels[selected_format]

    uploader_key = f"cricket_documents_v130_{st.session_state.get('document_uploader_version', 0)}"
    uploaded_files = st.file_uploader(
        "Select one or more files",
        accept_multiple_files=True,
        type=DOCUMENT_TYPES,
        key=uploader_key,
        help="Up to 200 MB per file. Supported: PDF, DOCX, PPTX, HTML, Markdown, text, CSV, Excel and JSON/Parquet.",
    )
    with st.expander("Advanced document maintenance", expanded=False):
        force_reindex = st.checkbox(
            "Rebuild the index for files already uploaded",
            value=False,
            key="force_reindex_v130",
            help="Use this only to repair an incomplete index or rebuild after parser, chunking, or embedding changes.",
        )
    if st.button("Index selected documents", type="primary", disabled=not uploaded_files):
        failures = 0
        progress = st.progress(0.0)
        status = st.empty()
        for index, uploaded in enumerate(uploaded_files, start=1):
            status.info(f"Processing {uploaded.name} ({index}/{len(uploaded_files)})…")
            try:
                response = requests.post(
                    f"{API_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded.name,
                            uploaded.getvalue(),
                            uploaded.type or "application/octet-stream",
                        )
                    },
                    data={
                        "force_reindex": str(force_reindex).lower(),
                        "dataset_scope": document_scope,
                        "format_scope": document_format_scope,
                    },
                    timeout=REQUEST_TIMEOUT,
                )
                response.raise_for_status()
                result = response.json()
                if result.get("already_ingested"):
                    st.info(f"{uploaded.name} is already indexed. Enable reindexing only when you intend to rebuild it.")
                else:
                    st.success(
                        f"{uploaded.name} · {result.get('chunks_indexed', 0):,} chunks · "
                        f"{result.get('page_count', 0):,} pages · "
                        f"format {result.get('format_scope', document_format_scope)}"
                    )
            except Exception as exc:
                failures += 1
                st.error(f"{uploaded.name}: {exc}")
            progress.progress(index / len(uploaded_files))
        status.empty()
        if failures == 0:
            st.session_state.document_uploader_version = st.session_state.get("document_uploader_version", 0) + 1
        st.rerun()

    st.divider()
    st.subheader("Indexed documents")
    if not documents:
        st.info("Your knowledge base is empty. Upload an official playing-conditions document to get started.")
        return

    for document in documents:
        filename = document.get("filename", "Untitled document")
        status = document.get("status", "unknown")
        with st.expander(f"📄 {filename}  ·  {status}", expanded=False):
            details = st.columns(3)
            details[0].caption(f"Format: **{document.get('format_scope', 'ALL_FORMATS')}**")
            details[1].caption(f"Chunks: **{document.get('chunk_count', 0):,}**")
            details[2].caption(f"Pages: **{document.get('page_count', 0):,}**")
            st.caption(f"Uploaded: {display_date(document.get('created_at'))} · Type: {document.get('kind', 'unknown')}")
            linked_scope = document.get("dataset_scope", "all")
            if linked_scope == "all":
                scope_name = "All Cricket / global"
            else:
                linked_dataset = next((d for d in datasets if d["dataset_id"] == linked_scope), None)
                scope_name = linked_dataset["dataset_name"] if linked_dataset else "Unknown or migrated dataset"
            st.caption(f"Knowledge scope: {scope_name}")
            if status == "ready" and not document.get("page_count"):
                st.warning("This document has no page provenance. Consider rebuilding its index.")
            confirm_key = f"confirm_delete_document_{document['document_id']}"
            confirmed = st.checkbox("Confirm permanent deletion", key=confirm_key)
            if st.button(
                "Delete document and indexed passages",
                key=f"delete_document_{document['document_id']}",
                disabled=not confirmed,
            ):
                try:
                    api_delete(f"/documents/{document['document_id']}")
                    st.success(f"Deleted {filename} from document storage and retrieval indexes.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Document deletion failed: {exc}")


def render_datasets_workspace(datasets: list[dict[str, Any]]) -> None:
    st.markdown('<div class="app-eyebrow">Structured match data</div>', unsafe_allow_html=True)
    st.title("Datasets")
    st.caption("Manage versioned Cricsheet imports. Imports are appended; existing dataset versions are not overwritten.")

    total_matches = sum(int(item.get("matches_count") or 0) for item in datasets)
    total_deliveries = sum(int(item.get("deliveries_count") or 0) for item in datasets)
    metric_cols = st.columns(3)
    metric_cols[0].metric("Imported datasets", len(datasets))
    metric_cols[1].metric("Matches", f"{total_matches:,}")
    metric_cols[2].metric("Deliveries", f"{total_deliveries:,}")

    st.subheader("Import a Cricsheet archive")
    feedback = st.session_state.pop(FEEDBACK_KEY, None)
    if feedback:
        st.success(feedback)
    # Never mutate a widget's key after its widget has been instantiated. A
    # post-import rerun rotates the widget keys and leaves its old state alone.
    import_epoch = int(st.session_state.get(EPOCH_KEY, 0))
    name_widget_key, archive_widget_key = import_widget_keys(import_epoch)
    left, right = st.columns([1.3, 1])
    with left:
        dataset_name = st.text_input("Dataset display name", placeholder="e.g. SA20 2025", key=name_widget_key)
        zip_file = st.file_uploader("Cricsheet JSON ZIP", type=["zip"], key=archive_widget_key)
        if st.button("Import as a new dataset", type="primary", disabled=zip_file is None):
            with st.spinner("Importing and validating match files…"):
                try:
                    response = requests.post(
                        f"{API_URL}/cricsheet/import",
                        files={"file": (zip_file.name, zip_file.getvalue(), "application/zip")},
                        data={"dataset_name": dataset_name.strip() or zip_file.name.rsplit(".", 1)[0]},
                        timeout=REQUEST_TIMEOUT,
                    )
                    response.raise_for_status()
                    result = response.json()
                    if result.get("already_imported"):
                        feedback = f"This exact archive is already imported as {result.get('dataset_name')}."
                    else:
                        feedback = (
                            f"Added {result['dataset_name']}: {result['matches_count']:,} matches and "
                            f"{result['deliveries_count']:,} deliveries. Older imports were preserved."
                        )
                    queue_import_success(st.session_state, feedback, import_epoch)
                    st.session_state["query_dataset_scope_v123"] = "All imported datasets"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Dataset import failed: {exc}")
    with right:
        st.markdown("#### Import safety")
        st.markdown(
            "- Each import is stored as a separate version.\n"
            "- Identical archives are detected by content fingerprint.\n"
            "- The default chat scope includes all imported versions.\n"
            "- Deleting a dataset is permanent and may also remove documents scoped only to it."
        )

    st.divider()
    st.subheader("Dataset history")
    if not datasets:
        st.info("No Cricsheet datasets imported yet.")
        return

    try:
        scope_labels, scope_values = dataset_scope_choices(datasets)
        scope_key = "query_dataset_scope_v123"
        if st.session_state.get(scope_key) not in scope_labels:
            st.session_state[scope_key] = scope_labels[0]
        table_label = st.selectbox("Preview table counts for", scope_labels, key="dataset_table_scope_v130")
        table_scope = scope_values[scope_labels.index(table_label)]
        table_rows = api_get("/tables", params={"dataset_id": table_scope})
        if table_rows:
            st.dataframe(table_rows, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"Could not load table metadata: {exc}")

    for item in datasets:
        with st.expander(f"{item['dataset_name']}  ·  {item['matches_count']:,} matches", expanded=False):
            info_cols = st.columns(4)
            info_cols[0].metric("Matches", f"{item['matches_count']:,}")
            info_cols[1].metric("Deliveries", f"{item['deliveries_count']:,}")
            info_cols[2].metric("Competitions", len(item.get("competitions") or []))
            info_cols[3].metric("Seasons", len(item.get("seasons") or []))
            st.caption(f"Imported: {display_date(item.get('imported_at'))} · Source: {item.get('source_filename', 'Unknown')}")
            if item.get("competitions"):
                st.markdown("**Competitions:** " + ", ".join(item["competitions"]))
            if item.get("seasons"):
                st.markdown("**Seasons:** " + ", ".join(item["seasons"]))
            confirm_key = f"confirm_delete_dataset_{item['dataset_id']}"
            confirmed = st.checkbox("Confirm permanent deletion", key=confirm_key)
            if st.button(
                "Delete dataset and its exclusively scoped documents",
                key=f"delete_dataset_{item['dataset_id']}",
                disabled=not confirmed,
            ):
                try:
                    deleted = api_delete(f"/datasets/{item['dataset_id']}")
                    st.success(
                        f"Deleted {deleted['dataset_name']}: {deleted['matches_deleted']:,} matches, "
                        f"{deleted['deliveries_deleted']:,} deliveries and {deleted['documents_deleted']} documents."
                    )
                    if st.session_state.get("dataset_scope") == item["dataset_id"]:
                        st.session_state.dataset_scope = "all"
                    st.session_state["query_dataset_scope_v123"] = "All imported datasets"
                    st.session_state["document_knowledge_scope_v123"] = "All Cricket · global rules/reference"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Dataset deletion failed: {exc}")


# Load API state before rendering navigation so the current conversation can be marked active.
try:
    conversations, documents, datasets = load_shell()
except Exception as exc:
    st.title("🏏 Cricket AI")
    st.error(f"Cannot connect to the backend at {API_URL}: {exc}")
    st.info("Start the FastAPI backend and confirm Ollama and Qdrant are running.")
    st.stop()

conversation_ids = {item["conversation_id"] for item in conversations}
active_id = st.session_state.get("active_conversation_id")
if active_id not in conversation_ids:
    if conversations:
        active_id = conversations[0]["conversation_id"]
    else:
        created = api_post("/conversations", json={"title": "New chat"})
        active_id = created["conversation_id"]
        conversations = api_get("/conversations")
    st.session_state.active_conversation_id = active_id

with st.sidebar:
    st.markdown("# 🏏 Cricket AI")
    st.caption("Your local cricket assistant")
    if st.button("＋  New chat", type="primary", width="stretch", key="new_chat_v130"):
        created = api_post("/conversations", json={"title": "New chat"})
        st.session_state.active_conversation_id = created["conversation_id"]
        st.session_state.active_workspace_v130 = "Chat"
        st.rerun()

    st.divider()
    st.markdown("**YOUR CHATS**")
    if not conversations:
        st.caption("No conversations yet.")
    for conversation in conversations:
        conversation_id = conversation["conversation_id"]
        title = (conversation.get("title") or "New chat").strip()
        label = title if len(title) <= 34 else title[:31].rstrip() + "…"
        is_active = conversation_id == active_id
        if st.button(
            ("●  " if is_active else "   ") + label,
            key=f"conversation_{conversation_id}",
            type="primary" if is_active else "secondary",
            width="stretch",
            help=title,
        ):
            st.session_state.active_conversation_id = conversation_id
            st.session_state.active_workspace_v130 = "Chat"
            st.rerun()

    st.divider()
    with st.expander("Conversation options", expanded=False):
        st.caption("Delete only the currently selected conversation. Dataset and document records remain unchanged.")
        confirm_chat_delete = st.checkbox("Confirm delete current chat", key=f"confirm_chat_delete_{active_id}")
        if st.button("Delete current chat", disabled=not confirm_chat_delete, width="stretch"):
            try:
                api_delete(f"/conversations/{active_id}")
                st.session_state.pop("active_conversation_id", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not delete conversation: {exc}")

st.markdown('<div class="app-eyebrow">LOCAL CRICKET INTELLIGENCE</div>', unsafe_allow_html=True)
workspace_options = ["Chat", "Knowledge base", "Datasets"]
workspace = st.radio(
    "Workspace",
    workspace_options,
    horizontal=True,
    label_visibility="collapsed",
    key="active_workspace_v130",
)

if workspace == "Chat":
    try:
        active_conversation = api_get(f"/conversations/{active_id}")
    except Exception as exc:
        st.error(f"Could not load the selected conversation: {exc}")
        st.stop()
    render_chat_workspace(active_conversation, datasets)
elif workspace == "Knowledge base":
    render_knowledge_workspace(documents, datasets)
else:
    render_datasets_workspace(datasets)
