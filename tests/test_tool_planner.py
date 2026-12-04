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


def test_tool_planner_accepts_join_free_keyed_query_bundle(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    import backend.query.tool_planner as tool_planner

    monkeypatch.setattr(
        tool_planner,
        "chat",
        lambda *args, **kwargs: json.dumps({
            "action": "sql",
            "sql": None,
            "sql_queries": [
                {"name": "matches", "purpose": "Match-level results", "sql": "SELECT dataset_id, match_id FROM matches"},
                {"name": "deliveries", "purpose": "Delivery-level runs", "sql": "SELECT dataset_id, match_id FROM deliveries"},
            ],
            "reason": "The request needs both match and delivery evidence.",
            "uses_context": False,
        }),
    )
    monkeypatch.setattr(tool_planner.dataset_store, "schema_context", lambda scope: "matches; deliveries")
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])

    plan = build_tool_plan(
        "Combine match results with delivery runs by match",
        history=[], dataset_scope="all", has_tables=True, has_documents=False,
    )

    assert plan is not None and len(plan.planner_queries) == 2
    assert plan.planner_sql is None
    assert all("dataset_id" in item["sql"] and "match_id" in item["sql"] for item in plan.planner_queries)


def test_tool_planner_promotes_single_query_array_to_regular_sql(monkeypatch):
    from backend.query.tool_planner import build_tool_plan
    import backend.query.tool_planner as tool_planner

    monkeypatch.setattr(tool_planner, "chat", lambda *args, **kwargs: json.dumps({
        "action": "sql",
        "sql": None,
        "sql_queries": [{
            "name": "career total", "purpose": "Total runs for the resolved player",
            "sql": "SELECT SUM(batter_runs) AS total_runs FROM deliveries WHERE batter_person_id = 'p1'",
        }],
        "reason": "One source is sufficient.",
        "uses_context": False,
    }))
    monkeypatch.setattr(tool_planner.dataset_store, "schema_context", lambda scope: "deliveries")
    monkeypatch.setattr(tool_planner.db, "list_documents", lambda workspace: [])
    monkeypatch.setattr(tool_planner.db, "list_datasets", lambda: [])

    plan = build_tool_plan(
        "How many runs has the player scored in total?", history=[], dataset_scope="all",
        has_tables=True, has_documents=False,
    )

    assert plan is not None
    assert plan.planner_queries == []
    assert "SUM(batter_runs)" in (plan.planner_sql or "")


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


def test_tool_sql_uses_stable_player_id_without_requiring_display_label():
    from backend.services.nl2sql import validate_sql

    safe = validate_sql(
        "SELECT SUM(batter_runs) AS total_runs FROM deliveries "
        "WHERE batter_person_id = 'person-123'",
        question="How many runs has the player scored?",
        query_plan={
            "execution_mode": "llm_tool_planner",
            "entity_type": "player",
            "entity": "Example Player",
            "filters": {"player_person_id": "person-123"},
        },
    )
    assert "batter_person_id = 'person-123'" in safe


def test_tool_execution_enforces_resolved_player_id_when_planner_omits_it(monkeypatch):
    from backend.services import nl2sql

    executed = []

    def execute(sql, scope):
        executed.append(sql)
        return ([{"total_runs": 2334}], 0.01)

    monkeypatch.setattr(nl2sql.dataset_store, "execute_query", execute)
    result = nl2sql.run_nl2sql(
        "How many runs has Sachin Tendulkar scored in IPL?",
        dataset_scope="all",
        query_plan={
            "execution_mode": "llm_tool_planner", "operation": "tool_sql",
            "entity_type": "player", "entity": "SR Tendulkar",
            "filters": {"player_person_id": "d2c2b2d5"},
        },
        sql_override=(
            "SELECT SUM(d.batter_runs) AS total_runs FROM deliveries d "
            "WHERE d.batter = 'Sachin Tendulkar'"
        ),
    )

    assert result["rows"] == [{"total_runs": 2334}]
    assert "d.batter_person_id = 'd2c2b2d5'" in executed[0]


def test_tool_execution_constrains_unsafe_name_or_with_resolved_id(monkeypatch):
    from backend.services import nl2sql

    executed = []

    def execute(sql, scope):
        executed.append(sql)
        return ([{"total_runs": 2334}], 0.01)

    monkeypatch.setattr(nl2sql.dataset_store, "execute_query", execute)
    nl2sql.run_nl2sql(
        "How many runs has Sachin Tendulkar scored in IPL?",
        dataset_scope="all",
        query_plan={
            "execution_mode": "llm_tool_planner", "operation": "tool_sql",
            "entity_type": "player", "entity": "SR Tendulkar",
            "filters": {"player_person_id": "d2c2b2d5"},
        },
        sql_override=(
            "SELECT SUM(d.batter_runs) AS total_runs FROM deliveries d "
            "WHERE d.batter = 'SR Tendulkar' OR d.batter_person_id = 'd2c2b2d5' "
            "AND d.dataset_id = 'ipl'"
        ),
    )

    assert "AND d.batter_person_id = 'd2c2b2d5'" in executed[0]


def test_tool_sql_rejects_identity_id_bypassed_by_or_label_match():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="stable player identity filter"):
        validate_sql(
            "SELECT SUM(d.batter_runs) AS total_runs FROM deliveries d "
            "WHERE d.batter = 'V Kohli' OR d.batter_person_id = 'person-123' "
            "AND d.dataset_id = 'dataset-1'",
            question="How many runs has the player scored in total?",
            query_plan={
                "execution_mode": "llm_tool_planner", "entity_type": "player",
                "entity": "V Kohli", "filters": {"player_person_id": "person-123"},
            },
        )


def test_tool_sql_rejects_unrequested_match_grain_for_player_total():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="unrequested dimensions.*dataset_id, match_id"):
        validate_sql(
            "SELECT SUM(d.batter_runs) AS total_runs FROM deliveries d "
            "WHERE d.batter_person_id = 'person-123' GROUP BY d.dataset_id, d.match_id",
            question="How many runs has the player scored in total in IPL?",
            query_plan={
                "execution_mode": "llm_tool_planner", "entity_type": "player",
                "entity": "V Kohli", "filters": {"player_person_id": "person-123"},
            },
        )


def test_tool_sql_resolves_group_ordinal_to_selected_dimension():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="unrequested dimensions: dataset_id"):
        validate_sql(
            "SELECT d.dataset_id, SUM(d.batter_runs) AS total_runs FROM deliveries d GROUP BY 1",
            question="How many runs were scored in total?",
            query_plan={"execution_mode": "llm_tool_planner"},
        )


def test_tool_sql_rejects_group_ordinal_pointing_to_aggregate():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="GROUP BY ordinal cannot refer to an aggregate"):
        validate_sql(
            "SELECT SUM(batter_runs) AS total_runs FROM deliveries GROUP BY 1",
            question="How many runs were scored in total?",
            query_plan={"execution_mode": "llm_tool_planner"},
        )


def test_tool_execution_removes_invalid_aggregate_group_ordinal(monkeypatch):
    from backend.services import nl2sql

    executed = []

    def execute(sql, scope):
        executed.append(sql)
        return ([{"total_runs": 38}], 0.01)

    monkeypatch.setattr(nl2sql.dataset_store, "execute_query", execute)
    result = nl2sql.run_nl2sql(
        "How many runs has MS Dhoni scored in IPL?",
        dataset_scope="all",
        query_plan={
            "execution_mode": "llm_tool_planner", "operation": "tool_sql",
            "entity_type": "player", "entity": "MS Dhoni",
            "filters": {"player_person_id": "player-dhoni"},
        },
        sql_override=(
            "SELECT SUM(d.batter_runs) AS total_runs FROM deliveries d "
            "WHERE d.batter = 'MS Dhoni' GROUP BY 1"
        ),
    )

    assert result["rows"] == [{"total_runs": 38}]
    assert "GROUP BY" not in executed[0].upper()
    assert "d.batter_person_id = 'player-dhoni'" in executed[0]


def test_tool_sql_allows_explicit_season_breakdown():
    from backend.services.nl2sql import validate_sql

    safe = validate_sql(
        "SELECT season, SUM(batter_runs) AS total_runs FROM deliveries GROUP BY season",
        question="How many runs were scored by season?",
        query_plan={"execution_mode": "llm_tool_planner"},
    )
    assert "GROUP BY season" in safe


def test_keyed_bundle_sql_requires_selected_match_keys_and_keyed_aggregate_grain():
    import pytest
    from backend.services.nl2sql import validate_sql

    plan = {"execution_mode": "llm_tool_planner", "requires_match_keys": True}
    with pytest.raises(ValueError, match="must select dataset_id and match_id"):
        validate_sql(
            "SELECT winner FROM matches",
            question="Get match winner",
            query_plan=plan,
        )
    with pytest.raises(ValueError, match="must group by dataset_id and match_id"):
        validate_sql(
            "SELECT dataset_id, match_id, SUM(batter_runs) AS runs FROM deliveries GROUP BY match_id",
            question="Get runs per match",
            query_plan=plan,
        )


def test_tool_sql_rejects_joins_even_when_match_count_is_distinct():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="SQL JOIN is not allowed"):
        validate_sql(
            "SELECT COUNT(DISTINCT m.match_id) AS matches FROM matches m "
            "JOIN deliveries d ON d.match_id = m.match_id",
            query_plan={"execution_mode": "llm_tool_planner"},
        )


def test_tool_sql_rejects_nested_source_subqueries():
    import pytest
    from backend.services.nl2sql import validate_sql

    with pytest.raises(ValueError, match="EXISTS subqueries"):
        validate_sql(
            "SELECT match_id FROM matches WHERE EXISTS "
            "(SELECT 1 FROM deliveries WHERE deliveries.match_id = matches.match_id)",
            query_plan={"execution_mode": "llm_tool_planner"},
        )


def test_competition_like_resolution_returns_all_partial_candidates():
    from backend.entities.resolver import resolve_competition_candidates

    candidates = resolve_competition_candidates(
        "How many matches in Premier?",
        ["Indian Premier League", "Premier Cricket Series", "Big Bash League"],
    )
    assert candidates == ["Indian Premier League", "Premier Cricket Series"]


def test_competition_catalogue_search_uses_parameterized_ilike(tmp_path, monkeypatch):
    import duckdb
    from backend import config
    from backend.entities.resolver import resolve_competition_candidates

    data_dir = tmp_path / "data"
    db_path = data_dir / "cricket" / "cricket_catalog.duckdb"
    db_path.parent.mkdir(parents=True)
    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE matches_all (dataset_id VARCHAR, competition VARCHAR)")
    con.execute("INSERT INTO matches_all VALUES ('one','Indian Premier League'), ('two','Big Bash League')")
    con.close()
    monkeypatch.setattr(config.settings, "data_dir", data_dir)

    result = resolve_competition_candidates("How many matches in Premier?", dataset_scope="all")
    assert result == ["Indian Premier League"]


def test_delivery_name_like_resolution_returns_ambiguity_candidates(tmp_path, monkeypatch):
    import duckdb
    from backend import config
    from backend.entities.resolver import resolve_player_from_deliveries

    data_dir = tmp_path / "data"
    db_path = data_dir / "cricket" / "cricket_catalog.duckdb"
    db_path.parent.mkdir(parents=True)
    con = duckdb.connect(str(db_path))
    con.execute(
        "CREATE TABLE deliveries_all (dataset_id VARCHAR, match_id VARCHAR, match_date VARCHAR, "
        "batter VARCHAR, batter_person_id VARCHAR, bowler VARCHAR, bowler_person_id VARCHAR)"
    )
    con.execute(
        "INSERT INTO deliveries_all VALUES "
        "('one','1','2024-01-01','R Example','person-r','Other','person-o'), "
        "('one','2','2024-01-02','A Example','person-a','Other','person-o')"
    )
    con.close()
    monkeypatch.setattr(config.settings, "data_dir", data_dir)

    result = resolve_player_from_deliveries("How many runs did Example score?", "all")
    assert result is not None and result["ambiguous"] is True
    assert {item["canonical_name"] for item in result["candidates"]} == {"R Example", "A Example"}


def test_sourced_register_resolves_aliases_to_imported_person_ids(tmp_path, monkeypatch):
    import csv
    import duckdb
    from backend import config
    from backend.entities.identity_registry import import_people_registry, resolve_player_from_registry

    data_dir = tmp_path / "data"
    db_path = data_dir / "cricket" / "cricket_catalog.duckdb"
    db_path.parent.mkdir(parents=True)
    con = duckdb.connect(str(db_path))
    con.execute(
        "CREATE TABLE deliveries_all (dataset_id VARCHAR, match_id VARCHAR, match_date VARCHAR, "
        "batter VARCHAR, batter_person_id VARCHAR, bowler VARCHAR, bowler_person_id VARCHAR, "
        "non_striker VARCHAR, non_striker_person_id VARCHAR, player_out VARCHAR, player_out_person_id VARCHAR)"
    )
    con.execute(
        "INSERT INTO deliveries_all VALUES "
        "('d','m1','2020-01-01','J Smith','person-j','Bowler','person-b','N S','person-n',NULL,NULL), "
        "('d','m2','2020-01-02','A Smith','person-a','Bowler','person-b','N S','person-n',NULL,NULL)"
    )
    con.close()
    people = tmp_path / "people.csv"
    names = tmp_path / "names.csv"
    people.write_text(
        "identifier,name,unique_name\nperson-j,John Smith,John Smith\n"
        "person-a,Alex Smith,Alex Smith\n",
        encoding="utf-8",
    )
    names.write_text(
        "identifier,name\nperson-j,Smith\nperson-a,Smith\nperson-j,Johnny Smith\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config.settings, "data_dir", data_dir)
    imported = import_people_registry(people, names, retrieved_at="2026-12-03T00:00:00Z")

    ambiguous = resolve_player_from_registry("How many runs has Smith scored?", "all")
    unique = resolve_player_from_registry("How many runs has Johnny Smith scored?", "all")
    assert imported["people_count"] == 2
    assert ambiguous is not None and ambiguous["ambiguous"] is True
    assert {row["person_id"] for row in ambiguous["candidates"]} == {"person-j", "person-a"}
    assert unique is not None and unique["person_id"] == "person-j"
    assert unique["canonical_name"] == "J Smith"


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


def test_tool_sql_repairs_once_after_execution_error(monkeypatch, caplog):
    import logging
    from backend.services import nl2sql

    caplog.set_level(logging.INFO, logger="cricket.sql")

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
    assert "SQL_REPAIR_TRIGGERED" in caplog.text
    assert "SQL_ATTEMPT_FAILED" not in caplog.text


def test_tool_sql_repairs_scalar_result_returning_multiple_rows(monkeypatch):
    from backend.services import nl2sql

    generated_feedback = []
    executed = []

    def generate(question, history, scope, error_feedback=None, query_plan=None):
        generated_feedback.append(error_feedback)
        return "SELECT SUM(batter_runs) AS total_runs FROM deliveries"

    def execute(sql, scope):
        executed.append(sql)
        if len(executed) == 1:
            return ([{"total_runs": 10}, {"total_runs": 20}], 0.01)
        return ([{"total_runs": 30}], 0.01)

    monkeypatch.setattr(nl2sql, "generate_sql", generate)
    monkeypatch.setattr(nl2sql.dataset_store, "execute_query", execute)
    monkeypatch.setattr(nl2sql, "validate_sql", lambda sql, **kwargs: sql)

    result = nl2sql.run_nl2sql(
        "How many runs were scored in total?", dataset_scope="all",
        query_plan={"execution_mode": "llm_tool_planner"},
        sql_override="SELECT SUM(batter_runs) AS total_runs FROM deliveries GROUP BY match_id",
    )

    assert result["rows"] == [{"total_runs": 30}]
    assert result["repair_attempts"] == 1
    assert "multiple rows for a scalar question" in generated_feedback[0]
    assert len(executed) == 2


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
