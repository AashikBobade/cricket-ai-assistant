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
