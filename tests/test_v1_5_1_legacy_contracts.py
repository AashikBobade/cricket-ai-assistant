from __future__ import annotations

import pytest


def _require_backend_dependencies():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")


def test_scope_free_deterministic_sql_does_not_open_dataset_registry(monkeypatch):
    _require_backend_dependencies()
    from backend import db
    from backend.services.nl2sql import deterministic_sql

    def unexpected_registry_access():
        raise AssertionError("A competition-free question must not access the dataset registry")

    monkeypatch.setattr(db, "list_datasets", unexpected_registry_access)
    sql = deterministic_sql("Which team won the most matches?", "all")
    assert sql
    assert "winner" in sql.lower()


def test_legacy_team_list_followup_preserves_user_competition_alias():
    _require_backend_dependencies()
    from backend.agents.graph import resolve_followup_question

    history = [
        {"role": "user", "content": "How many teams are there in IPL?"},
        {
            "role": "assistant",
            "content": "There are 15 distinct team names.",
            "sql": "SELECT COUNT(DISTINCT team) AS team_count FROM teams",
            "rows": [{"team_count": 15}],
        },
    ]
    resolved = resolve_followup_question("alright, list them all", history)
    assert "team names" in resolved.lower()
    assert "ipl" in resolved.lower()
    assert "indian premier league" in resolved.lower()


def test_legacy_team_list_formatter_names_distinct_team_names():
    _require_backend_dependencies()
    from backend.agents.graph import _format_simple_sql_answer

    answer = _format_simple_sql_answer(
        "List all teams in IPL",
        {
            "dataset_scope": "all",
            "rows": [{"team": "Chennai Super Kings"}, {"team": "Mumbai Indians"}],
        },
    )
    assert answer is not None
    assert "Chennai Super Kings" in answer
    assert "Mumbai Indians" in answer
    assert "2 distinct team names" in answer
