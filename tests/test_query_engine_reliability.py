"""Regression coverage for evidence-only routing and plan safety."""

from __future__ import annotations

import pytest


def _plan(question: str, history=None, **kwargs):
    from backend.query.planner import build_query_plan

    return build_query_plan(
        question,
        history=history,
        dataset_scope="all",
        use_llm_fallback=False,
        **kwargs,
    )


def test_explicit_scope_patch_reuses_the_previous_operation_not_the_previous_scope():
    first = _plan("How many teams are there in SA20?")
    history = [
        {"role": "user", "content": "How many teams are there in SA20?"},
        {"role": "assistant", "content": "Six.", "query_plan": first.to_dict()},
    ]

    patched = _plan("in IPL?", history=history)

    assert patched.route == "sql"
    assert patched.operation == "team_count"
    assert patched.competition == "Indian Premier League"
    assert patched.filters["competition"] == "Indian Premier League"
    assert patched.parser == "context_scope_patch"
    assert patched.slot_sources["competition"] == "question"


def test_short_team_name_reuses_the_immediate_team_metric_with_a_new_entity():
    first = _plan("Which team has won the most matches in IPL?")
    history = [
        {"role": "user", "content": "Which team has won the most matches in IPL?"},
        {"role": "assistant", "content": "Mumbai Indians.", "query_plan": first.to_dict()},
    ]

    patched = _plan("Chennai?", history=history)

    assert patched.route == "sql"
    assert patched.operation == "team_wins"
    assert patched.entity == "Chennai Super Kings"
    assert patched.competition == "Indian Premier League"
    assert patched.parser == "context_entity_patch"
    assert patched.slot_sources["entity"] == "question"


def test_in_total_clears_previous_scope_instead_of_inheriting_it():
    first = _plan("How many wickets has Rohit Sharma taken in IPL 2026?")
    history = [{"role": "assistant", "content": "None.", "query_plan": first.to_dict()}]

    plan = _plan("How many wickets has Rohit Sharma taken in total?", history=history)

    assert plan.operation == "player_wickets"
    assert plan.competition is None
    assert plan.season is None
    assert not plan.context_used


def test_latest_match_is_compiled_without_a_model_generated_sql_retry():
    from backend.query.compiler import compile_query_plan

    plan = _plan("Which team won the last match in IPL 2022?")

    assert plan.operation == "latest_match"
    sql = compile_query_plan(plan.to_dict())
    assert sql is not None
    assert "ORDER BY CAST(match_date AS DATE) DESC" in sql
    assert "Indian Premier League" in sql


def test_team_win_ordinal_uses_offset_in_the_compiled_query():
    from backend.query.compiler import compile_query_plan

    plan = _plan("Which team has won the second-most matches in IPL?")

    assert plan.operation == "team_wins"
    assert plan.rank == 2
    sql = compile_query_plan(plan.to_dict())
    assert sql is not None
    assert "OFFSET 1" in sql


def test_win_percentage_uses_team_appearances_not_raw_win_counts():
    from backend.query.compiler import compile_query_plan

    plan = _plan("Which team has the highest all-time win percentage in IPL?")

    assert plan.operation == "team_win_rate"
    sql = compile_query_plan(plan.to_dict())
    assert sql is not None
    assert "team1" in sql and "team2" in sql
    assert "win_percentage" in sql


def test_title_question_is_not_silently_answered_with_all_match_wins():
    plan = _plan("How many titles has Mumbai Indians won in IPL?")

    assert plan.operation == "clarification"
    assert plan.parser == "unsupported_match_stage"
    assert "match-stage" in (plan.clarification or "")


def test_unavailable_competition_is_not_inherited_from_context():
    previous = _plan("How many teams are there in SA20?")
    history = [{"role": "assistant", "content": "Six.", "query_plan": previous.to_dict()}]

    # The live local catalogue now includes BBL; use a deliberately absent
    # competition so this regression remains valid as snapshots are imported.
    plan = _plan("in Never Imported Premier League?", history=history)

    assert plan.operation == "clarification"
    assert plan.parser == "unavailable_competition_scope"
    assert plan.competition is None


@pytest.mark.parametrize(
    "question",
    [
        "Who hit the most sixes in IPL?",
        "How many no-balls were bowled in IPL?",
        "What is V Kohli's batting average?",
        "Show V Kohli's runs by season",
        "Compare V Kohli and RG Sharma in IPL",
        "What happened in the last match?",
    ],
)
def test_uncovered_analytics_use_schema_grounded_sql(question):
    plan = _plan(question)

    assert plan.route == "sql"
    assert plan.operation == "custom_sql"
    assert plan.execution_mode == "schema_grounded_sql"


def test_rule_counting_question_stays_document_grounded():
    plan = _plan("Does a wide ball count as a valid delivery?")

    assert plan.route == "rag"
    assert plan.operation == "document_question"


def test_llm_plan_drops_literal_nulls_and_invalid_format(monkeypatch):
    import backend.services.llm as llm
    from backend.query.planner import build_query_plan

    monkeypatch.setattr(
        llm,
        "chat",
        lambda *args, **kwargs: (
            '{"route":"sql","operation":"custom_sql","metric":"null",'
            '"entity":"null","competition":"null","format":"ODI|T20|TEST",'
            '"season":"none","clarification":"null","rank":"1","limit":"1",'
            '"confidence":"0.9"}'
        ),
    )

    plan = build_query_plan("Please tell me something unusual", use_llm_fallback=True)

    assert plan.parser == "llm_json"
    assert plan.execution_mode == "llm_plan_validated"
    assert plan.metric is None
    assert plan.entity is None
    assert plan.competition is None
    assert plan.format is None
    assert plan.season is None
    assert plan.clarification is None


def test_custom_sql_cannot_omit_an_explicit_resolved_entity():
    pytest.importorskip("sqlglot")
    from backend.services.nl2sql import validate_sql

    plan = {
        "operation": "custom_sql",
        "metric": "custom_analytics",
        "entity": "V Kohli",
        "competition": "Indian Premier League",
    }
    with pytest.raises(ValueError, match="resolved entity"):
        validate_sql(
            "SELECT COUNT(*) AS deliveries FROM deliveries "
            "WHERE competition = 'Indian Premier League'",
            query_plan=plan,
        )


def test_quick_rag_synthesises_from_cited_evidence(monkeypatch):
    from backend.agents import graph
    from backend.query.models import QueryPlan

    source = {
        "document_id": "test-rulebook",
        "filename": "rules.pdf",
        "page_number": 7,
        "section": "Example rule",
        "content": "The retrieved rule is stated in this passage.",
        "format_scope": "ALL_FORMATS",
        "requested_format": "ALL_FORMATS",
    }
    monkeypatch.setattr(
        graph,
        "build_tool_plan",
        lambda *args, **kwargs: QueryPlan(
            original_question="What are the rules for a wide ball?",
            resolved_question="What are the rules for a wide ball?",
            route="rag",
            operation="document_question",
            tool_action="rag",
            execution_mode="llm_tool_planner",
        ),
    )
    monkeypatch.setattr(graph, "_retrieve", lambda *args, **kwargs: [source])
    monkeypatch.setattr(
        graph,
        "_synthesise",
        lambda *args, **kwargs: (
            "The retrieved rule is stated in this passage. "
            "[rules.pdf, page 7, Example rule]"
        ),
    )

    result = graph.run_chat("What are the rules for a wide ball?", mode="quick")

    assert result["provenance"]["answer_source"] == "retrieved_document_evidence_llm_synthesis"
    assert "The retrieved rule is stated in this passage" in result["answer"]
    assert "[rules.pdf, page 7, Example rule]" in result["answer"]


def test_planner_query_bundle_merges_by_dataset_and_match_ids(monkeypatch):
    from backend.agents import graph

    results = [
        {
            "sql": "SELECT dataset_id, match_id, winner FROM matches",
            "rows": [{"dataset_id": "d1", "match_id": "m1", "winner": "Team A"}],
            "execution_seconds": 0.01,
            "repair_attempts": 0,
        },
        {
            "sql": "SELECT dataset_id, match_id, SUM(batter_runs) AS runs FROM deliveries GROUP BY dataset_id, match_id",
            "rows": [{"dataset_id": "d1", "match_id": "m1", "runs": 42}],
            "execution_seconds": 0.02,
            "repair_attempts": 0,
        },
    ]
    calls = []
    plans = []

    def fake_run(question, **kwargs):
        calls.append((question, kwargs["sql_override"]))
        plans.append(kwargs["query_plan"])
        return results[len(calls) - 1]

    monkeypatch.setattr(graph.nl2sql, "run_nl2sql", fake_run)
    merged = graph._run_planner_query_bundle(
        {
            "execution_mode": "llm_tool_planner",
            "planner_queries": [
                {"name": "match", "purpose": "Get the match result", "sql": "SELECT ..."},
                {"name": "batting", "purpose": "Get batting runs by match", "sql": "SELECT ..."},
            ],
        },
        "Show results and batting runs",
        [],
        "all",
        "request-1",
    )

    assert len(calls) == 2
    assert all(plan["requires_match_keys"] is True for plan in plans)
    assert merged["rows"] == [{
        "dataset_id": "d1", "match_id": "m1",
        "match": [{"winner": "Team A"}], "batting": [{"runs": 42}],
    }]
    assert len(merged["query_results"]) == 2
