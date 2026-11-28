"""Regression tests for Cricket AI V1.3 follow-ups, routing and rule retrieval."""

from __future__ import annotations

from pathlib import Path

import ast
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_sources_parse():
    for path in ROOT.rglob("*.py"):
        if ".venv" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_no_ball_query_expansion_targets_core_clauses():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.services.retrieval import _query_variants

    variants = _query_variants("What are the rules regarding a no-ball in ODI?")
    combined = " ".join(variants).lower()
    assert "21.5" in combined
    assert "21.6" in combined
    assert "21.10" in combined
    assert "21.15" in combined
    assert "21.17" in combined
    assert "17.3" in combined


def test_format_same_followup_resolves_to_comparison():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.agents.graph import choose_route, resolve_followup_question

    history = [
        {"role": "user", "content": "What are the rules regarding a no-ball in ODI?"},
        {
            "role": "assistant",
            "content": "A no-ball incurs a one-run penalty under the ODI playing conditions.",
            "sources": [{"filename": "odi.pdf", "format_scope": "ODI"}],
        },
    ]
    resolved = resolve_followup_question("its the same as T20 correct?", history)
    assert "ODI" in resolved
    assert "T20" in resolved
    assert "no-ball" in resolved.lower() or "no ball" in resolved.lower()
    assert choose_route(resolved, has_tables=True, has_documents=True, history=history) == "rag"


def test_tournament_followup_resolves_to_match_competition_query():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.agents.graph import choose_route, resolve_followup_question
    from backend.services.nl2sql import deterministic_sql

    history = [
        {"role": "user", "content": "How many matches are in the dataset?"},
        {
            "role": "assistant",
            "content": "There are 1,373 matches in the dataset.",
            "sql": "SELECT COUNT(*) AS total_matches FROM matches",
            "rows": [{"total_matches": 1373}],
        },
    ]
    resolved = resolve_followup_question("which tournaments do they belong to?", history)
    assert choose_route(resolved, has_tables=True, has_documents=True, history=history) == "sql"
    sql = deterministic_sql(resolved, "all")
    assert sql is not None
    assert "GROUP BY competition" in sql
    assert "COUNT(*) AS match_count" in sql
    assert "deliveries" not in sql.lower()


def test_no_ball_validity_wording_guard_exists():
    graph = (ROOT / "backend/agents/graph.py").read_text(encoding="utf-8")
    assert "Never describe a No ball as a valid ball" in graph
    assert "only valid balls count among the six balls of an over" in graph


def test_chat_layout_separates_chat_history_from_data_tools():
    app = (ROOT / "frontend/app.py").read_text(encoding="utf-8")
    assert 'workspace_options = ["Chat", "Knowledge base", "Datasets"]' in app
    assert 'st.markdown("**YOUR CHATS**")' in app
    assert 'type="primary" if is_active else "secondary"' in app
    sidebar_source = app.split("with st.sidebar:", 1)[1].split("st.markdown('<div class=\"app-eyebrow\">LOCAL CRICKET INTELLIGENCE", 1)[0]
    assert "file_uploader" not in sidebar_source
    assert "Reasoning mode" not in sidebar_source
