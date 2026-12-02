from __future__ import annotations

import json


def test_tool_planner_emits_a_validated_head_to_head_sql_action(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    from backend.services import nl2sql
    import backend.query.tool_planner as tool_planner

    monkeypatch.setattr(
        tool_planner,
        "chat",
        lambda *args, **kwargs: json.dumps({
            "action": "sql",
            "sql": "SELECT match_date, team1, team2, winner FROM matches "
            "WHERE season = '2026' AND ((team1 = 'Mumbai Indians' AND team2 = 'Chennai Super Kings') "
            "OR (team1 = 'Chennai Super Kings' AND team2 = 'Mumbai Indians')) ORDER BY match_date",
            "reason": "The match table contains both teams and winner.",
            "uses_context": False,
        }),
    )
    monkeypatch.setattr(
        tool_planner.dataset_store,
        "schema_context",
        lambda scope: "matches rows=1; columns=match_date, season, team1, team2, winner",
    )
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])

    plan = build_tool_plan(
        "Who won Mumbai Indians vs Chennai Super Kings in 2026?",
        history=[], dataset_scope="all", has_tables=True, has_documents=False,
    )

    assert plan is not None
    assert plan.execution_mode == "llm_tool_planner"
    assert plan.tool_action == "sql"
    assert plan.operation == "tool_sql"
    assert "team1" in (plan.planner_sql or "")
    safe = nl2sql.validate_sql(
        plan.planner_sql or "", question=plan.original_question, query_plan=plan.to_dict()
    )
    assert "SELECT" in safe.upper()


def test_tool_planner_uses_clarification_for_ambiguous_context(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    import backend.query.tool_planner as tool_planner

    monkeypatch.setattr(
        tool_planner,
        "chat",
        lambda *args, **kwargs: (
            '{"action":"clarify","sql":null,"retrieval_query":null,'
            '"clarification":"Do you mean the second-ranked team overall or a second result for Chennai?",'
            '"reason":"The prior turn contains both a rank and a team.","uses_context":true}'
        ),
    )
    monkeypatch.setattr(tool_planner.dataset_store, "schema_context", lambda scope: "matches columns=team1, team2, winner")
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])

    plan = build_tool_plan("second number?", history=[{"role": "assistant", "content": "Chennai has 148 wins."}], dataset_scope="all", has_tables=True, has_documents=False)

    assert plan is not None
    assert plan.operation == "clarification"
    assert plan.context_used


def test_tool_planner_prompt_documents_fixture_number_semantics(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    import backend.query.tool_planner as tool_planner

    captured = {}

    def response(messages, **kwargs):
        captured["prompt"] = messages[-1]["content"]
        return '{"action":"clarify","clarification":"Which competition?","reason":"scope is absent","uses_context":false}'

    monkeypatch.setattr(tool_planner, "chat", response)
    monkeypatch.setattr(tool_planner.dataset_store, "schema_context", lambda scope: "matches columns=match_id, event_match_number, event_stage")
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])

    build_tool_plan("Who won match 45?", history=[], dataset_scope="all", has_tables=True, has_documents=False)

    assert "event_match_number" in captured["prompt"]
    assert "source-record identifier" in captured["prompt"]
    assert "fixture number" in captured["prompt"]


def test_tool_planner_receives_resolved_scorecard_player(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    import backend.query.tool_planner as tool_planner

    captured = {}

    def response(messages, **kwargs):
        captured["prompt"] = messages[-1]["content"]
        return json.dumps({
            "action": "sql",
            "sql": "SELECT SUM(batter_runs) AS total_runs FROM deliveries WHERE batter = 'HH Pandya'",
            "reason": "resolved player",
            "uses_context": False,
        })

    monkeypatch.setattr(tool_planner, "chat", response)
    monkeypatch.setattr(tool_planner.dataset_store, "schema_context", lambda scope: "deliveries columns=batter,batter_runs,bowler,bowler_wickets")
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])

    plan = build_tool_plan(
        "How many runs has Hardik Pandya scored in IPL?",
        history=[], dataset_scope="all", has_tables=True, has_documents=False,
        player_hint={"canonical_name": "HH Pandya", "matched_by": "alias", "confidence": 1.0},
    )

    assert plan is not None
    assert plan.entity == "HH Pandya"
    assert plan.filters["entity_resolution"] == "alias"
    assert '"canonical_name": "HH Pandya"' in captured["prompt"]
    assert "SUM(deliveries.bowler_wickets)" in captured["prompt"]


def test_tool_sql_rejects_batter_grouped_wicket_ranking():
    import pytest
    from backend.services.nl2sql import validate_sql

    plan = {"execution_mode": "llm_tool_planner", "tool_action": "sql"}
    with pytest.raises(ValueError, match="Wicket rankings must identify and group by bowler"):
        validate_sql(
            "SELECT batter, SUM(bowler_wickets) AS wickets FROM deliveries GROUP BY batter ORDER BY wickets DESC",
            question="Who took the most wickets?", query_plan=plan,
        )


def test_tool_sql_accepts_qualified_bowler_aggregate():
    from backend.services.nl2sql import validate_sql

    safe = validate_sql(
        "SELECT d.bowler, SUM(d.bowler_wickets) AS total_wickets FROM deliveries d "
        "WHERE d.competition = 'Indian Premier League' GROUP BY d.bowler "
        "ORDER BY total_wickets DESC LIMIT 1",
        question="Who has taken the most wickets in IPL?",
        query_plan={"execution_mode": "llm_tool_planner"},
    )

    assert "SUM(d.bowler_wickets)" in safe


def test_player_name_resolution_exposes_matched_alias_for_scorecard_rewrite():
    from backend.entities.resolver import extract_player_from_question

    resolved = extract_player_from_question("How many runs has Hardik Pandya scored in IPL?")

    assert resolved["canonical_name"] == "HH Pandya"
    assert resolved["matched_text"] == "Hardik Pandya"


def test_tool_plan_preserves_explicit_competition_for_answer_scope(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    import backend.query.tool_planner as tool_planner

    monkeypatch.setattr(
        tool_planner, "chat",
        lambda *args, **kwargs: json.dumps({
            "action": "sql",
            "sql": "SELECT COUNT(*) AS total_matches FROM matches WHERE competition = 'Indian Premier League'",
            "reason": "scoped count",
            "uses_context": False,
        }),
    )
    monkeypatch.setattr(tool_planner.dataset_store, "schema_context", lambda scope: "matches columns=competition")
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])
    monkeypatch.setattr(tool_planner.db, "list_datasets", lambda: [{
        "dataset_id": "ipl-id", "competitions": ["Indian Premier League"],
    }])

    plan = build_tool_plan(
        "How many matches are there in IPL?", history=[], dataset_scope="all",
        has_tables=True, has_documents=False,
    )

    assert plan is not None
    assert plan.competition == "Indian Premier League"


def test_tool_sql_rejects_aggregate_inside_group_by():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="GROUP BY cannot contain an aggregate"):
        validate_sql(
            "SELECT COUNT(*) AS total_matches FROM matches UNION ALL "
            "SELECT COUNT(*) AS total_matches FROM deliveries GROUP BY COUNT(*)",
            question="How many matches are there?",
            query_plan={"execution_mode": "llm_tool_planner"},
        )


def test_tool_sql_repairs_once_after_execution_error(monkeypatch):
    from backend.services import nl2sql

    generated = []
    queries = []

    def generate(question, history, scope, error_feedback=None, query_plan=None):
        generated.append(error_feedback)
        return "SELECT COUNT(*) AS total_matches FROM matches"

    def execute(sql, scope):
        queries.append(sql)
        if len(queries) == 1:
            raise RuntimeError("binder error")
        return ([{"total_matches": 10}], 0.01)

    monkeypatch.setattr(nl2sql, "generate_sql", generate)
    monkeypatch.setattr(nl2sql.dataset_store, "execute_query", execute)
    monkeypatch.setattr(nl2sql, "validate_sql", lambda sql, **kwargs: sql)

    result = nl2sql.run_nl2sql(
        "How many matches are there?", dataset_scope="all",
        query_plan={"execution_mode": "llm_tool_planner"},
        sql_override="SELECT COUNT(*) FROM broken_table",
    )

    assert result["rows"] == [{"total_matches": 10}]
    assert result["repair_attempts"] == 1
    assert "binder error" in generated[0]
    assert len(queries) == 2


def test_tool_plan_repair_uses_llm_after_legacy_compiler_declines(monkeypatch):
    from backend.query import compiler
    from backend.services import nl2sql

    monkeypatch.setattr(compiler, "compile_query_plan", lambda plan: None)
    monkeypatch.setattr(nl2sql, "schema_context", lambda scope: ("matches columns=match_id", {"matches"}))
    monkeypatch.setattr(nl2sql.db, "list_tables", lambda workspace: [])
    monkeypatch.setattr(
        nl2sql, "chat",
        lambda *args, **kwargs: "SELECT COUNT(*) AS total_matches FROM matches",
    )

    sql = nl2sql.generate_sql(
        "How many matches are there?", dataset_scope="all",
        error_feedback="GROUP BY aggregate is invalid",
        query_plan={
            "execution_mode": "llm_tool_planner", "tool_action": "sql",
            "operation": "tool_sql", "metric": "ad_hoc_analytics",
        },
    )

    assert sql == "SELECT COUNT(*) AS total_matches FROM matches"
