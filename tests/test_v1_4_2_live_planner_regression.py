"""Regression tests for live-catalog planner edge cases."""
from __future__ import annotations

from backend.query.planner import build_query_plan
from backend.query.compiler import compile_query_plan


COMPETITIONS = ["Indian Premier League", "SA20"]


def _plan(question: str):
    return build_query_plan(
        question,
        has_documents=False,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=COMPETITIONS,
        allow_dynamic_player_lookup=False,
    )


def test_passive_ipl_match_count_is_not_misclassified_as_missing_player():
    plan = _plan("How many matches were played in IPL?")

    assert plan.route == "sql"
    assert plan.operation == "match_count"
    assert plan.metric == "matches"
    assert plan.competition == "Indian Premier League"

    sql = compile_query_plan(plan.to_dict())
    assert sql is not None
    assert "COUNT(*) AS total_matches" in sql
    assert "competition ILIKE 'Indian Premier League'" in sql


def test_explicit_unnamed_player_match_question_still_asks_for_clarification():
    for question in (
        "How many matches has the player played in IPL?",
        "How many matches has he played in IPL?",
    ):
        plan = _plan(question)
        assert plan.route == "general"
        assert plan.operation == "clarification"
        assert plan.clarification


def test_named_player_match_count_remains_player_specific_sql():
    plan = _plan("How many matches has Rohit Sharma played in IPL?")
    assert plan.route == "sql"
    assert plan.operation == "player_matches"
    assert plan.entity == "RG Sharma"
    assert plan.competition == "Indian Premier League"
