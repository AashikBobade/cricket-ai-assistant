"""Regression coverage for Cricket AI V1.3.2 query coverage and composer polish."""

from __future__ import annotations

from pathlib import Path
import ast

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_sources_parse():
    for path in ROOT.rglob("*.py"):
        if ".venv" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _require_backend_deps():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")


def test_team_count_and_list_use_both_sides_of_match(monkeypatch):
    _require_backend_deps()
    from backend.services import nl2sql

    monkeypatch.setattr(
        nl2sql.db,
        "list_datasets",
        lambda: [{"dataset_id": "ipl-1", "competitions": ["Indian Premier League"]}],
    )

    count_sql = nl2sql.deterministic_sql("How many teams are there in IPL?", "all")
    list_sql = nl2sql.deterministic_sql("Tell me the names of all teams in IPL", "all")

    assert count_sql is not None and "team_count" in count_sql
    assert "SELECT team1 AS team" in count_sql
    assert "SELECT team2 AS team" in count_sql
    assert "Indian Premier League" in count_sql
    assert list_sql is not None and "SELECT DISTINCT team" in list_sql
    assert "SELECT team2 AS team" in list_sql


def test_player_team_query_uses_batting_and_bowling_appearances(monkeypatch):
    _require_backend_deps()
    from backend.services import nl2sql

    monkeypatch.setattr(
        nl2sql.db,
        "list_datasets",
        lambda: [{"dataset_id": "ipl-1", "competitions": ["Indian Premier League"]}],
    )
    sql = nl2sql.deterministic_sql("Which team does V Kohli belong to in IPL?", "all")

    assert sql is not None
    assert "batter ILIKE '%V Kohli%'" in sql
    assert "bowler ILIKE '%V Kohli%'" in sql
    assert "batting_team AS team" in sql
    assert "bowling_team AS team" in sql
    assert "MAX(CAST(match_date AS VARCHAR)) AS last_seen" in sql


def test_team_list_followup_is_resolved_to_sql():
    _require_backend_deps()
    from backend.agents.graph import choose_route, resolve_followup_question

    history = [
        {"role": "user", "content": "How many teams are there in IPL?"},
        {
            "role": "assistant",
            "content": "There are 19 distinct team names.",
            "sql": "SELECT COUNT(DISTINCT team) AS team_count FROM teams",
            "rows": [{"team_count": 19}],
        },
    ]
    resolved = resolve_followup_question("alright, list them all", history)
    assert "team names" in resolved.lower()
    assert "ipl" in resolved.lower()
    assert choose_route(resolved, has_tables=True, has_documents=True, history=history) == "sql"


def test_player_team_pronoun_followup_uses_previous_scorer():
    _require_backend_deps()
    from backend.agents.graph import choose_route, resolve_followup_question

    history = [
        {"role": "user", "content": "Who scored the most runs?"},
        {
            "role": "assistant",
            "content": "V Kohli was the leading scorer.",
            "sql": "SELECT batter, SUM(batter_runs) AS player_runs FROM deliveries GROUP BY batter ORDER BY player_runs DESC LIMIT 1",
            "rows": [{"batter": "V Kohli", "player_runs": 9346}],
        },
    ]
    resolved = resolve_followup_question("which team does he play from", history)
    assert "V Kohli" in resolved
    assert choose_route(resolved, has_tables=True, has_documents=True, history=history) == "sql"


def test_team_question_routes_to_sql():
    _require_backend_deps()
    from backend.agents.graph import choose_route

    assert choose_route(
        "tell me the names of all these 19 teams in IPL", True, True
    ) == "sql"
    assert choose_route("Which team does V Kohli belong?", True, True) == "sql"


def test_simple_sql_formatter_uses_results_not_model_guessing():
    _require_backend_deps()
    from backend.agents.graph import _format_simple_sql_answer

    answer = _format_simple_sql_answer(
        "List all teams in IPL",
        {"dataset_scope": "all", "rows": [{"team": "Chennai Super Kings"}, {"team": "Mumbai Indians"}]},
    )
    assert answer is not None
    assert "Chennai Super Kings" in answer
    assert "Mumbai Indians" in answer
    assert "2 distinct team names" in answer

    affiliation = _format_simple_sql_answer(
        "Which team does V Kohli belong to?",
        {
            "dataset_scope": "all",
            "rows": [{"team": "Royal Challengers Bengaluru", "matches_played": 200, "last_seen": "2025-05-17"}],
        },
    )
    assert affiliation is not None
    assert "most recently recorded" in affiliation
    assert "Royal Challengers Bengaluru" in affiliation


def test_wide_and_no_ball_query_expansions_target_core_clauses():
    _require_backend_deps()
    from backend.services.retrieval import _query_variants

    wide = " ".join(_query_variants("What are the rules for a wide ball?" )).lower()
    assert "22.1" in wide
    assert "22.2" in wide
    assert "22.3" in wide
    assert "17.3" in wide

    no_ball = " ".join(_query_variants("What are the rules regarding a no-ball in ODI?")).lower()
    for clause in ("21.5", "21.6", "21.10", "21.15", "21.16", "21.17", "17.3"):
        assert clause in no_ball


def test_chat_composer_is_compact_and_bottom_surface_transparent():
    app = (ROOT / "frontend/app.py").read_text(encoding="utf-8")
    assert '[data-testid="stBottom"]' in app
    assert 'background: transparent !important' in app
    assert 'min-height: 2.25rem !important' in app
    assert 'height: 2.25rem !important' in app
