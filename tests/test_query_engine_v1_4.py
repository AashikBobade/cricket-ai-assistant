"""Dependency-light regression tests for Cricket AI V1.4 query planning."""
from __future__ import annotations

import json
from pathlib import Path

from backend.entities.resolver import extract_alias, load_aliases
from backend.query.answer import format_sql_answer
from backend.query.compiler import compile_query_plan
from backend.query.planner import build_query_plan

ROOT = Path(__file__).resolve().parents[1]
COMPETITIONS = ["Indian Premier League", "SA20"]


def _plan(question: str, history=None):
    return build_query_plan(
        question,
        history=history,
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=COMPETITIONS,
        allow_dynamic_player_lookup=False,
    )


def _history(question: str, rows=None):
    prior = _plan(question).to_dict()
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "previous result", "rows": rows or [], "query_plan": prior},
    ]


def test_full_250_case_query_planning_benchmark():
    benchmark_path = ROOT / "evaluation" / "datasets" / "benchmark_250.json"
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    assert payload["case_count"] == 250
    assert payload["distribution"] == {
        "sql": 100, "rag": 70, "terminology": 20, "followup": 40, "ambiguity": 20
    }

    failures = []
    for case in payload["cases"]:
        plan = _plan(case["question"], case.get("history")).to_dict()
        mismatches = {
            key: {"expected": expected, "actual": plan.get(key)}
            for key, expected in case["expected"].items()
            if plan.get(key) != expected
        }
        if mismatches:
            failures.append((case["id"], case["question"], mismatches))
    assert not failures, failures[:10]


def test_all_100_sql_benchmark_plans_compile_to_read_only_queries():
    benchmark_path = ROOT / "evaluation" / "datasets" / "benchmark_250.json"
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = [case for case in payload["cases"] if case["category"] == "sql"]
    assert len(cases) == 100
    failures = []
    for case in cases:
        plan = _plan(case["question"], case.get("history")).to_dict()
        sql = compile_query_plan(plan)
        if not sql or not sql.lstrip().upper().startswith(("SELECT", "WITH")):
            failures.append((case["id"], case["question"], plan, sql))
    assert not failures, failures[:10]


def test_ranks_use_requested_position_and_metric_order():
    second = _plan("Who scored the 2nd highest runs in IPL?")
    assert second.operation == "rank_players"
    assert second.metric == "batter_runs"
    assert second.rank == 2
    sql = compile_query_plan(second.to_dict())
    assert sql and "ORDER BY total_runs DESC" in sql
    assert "LIMIT 1 OFFSET 1" in sql

    best_economy = _plan("Who has the best economy rate in SA20?")
    sql = compile_query_plan(best_economy.to_dict())
    assert sql and "ORDER BY economy_rate ASC" in sql

    best_strike_rate = _plan("Who has the best strike rate in IPL?")
    sql = compile_query_plan(best_strike_rate.to_dict())
    assert sql and "ORDER BY strike_rate DESC" in sql


def test_team_queries_use_both_sides_and_scope_alias_normalization_to_competition():
    count = _plan("How many teams are there in IPL?")
    sql = compile_query_plan(count.to_dict())
    assert sql
    assert "SELECT CASE" in sql
    assert "THEN 'Royal Challengers Bengaluru'" in sql
    assert "THEN 'Delhi Capitals'" in sql
    assert "THEN 'Punjab Kings'" in sql
    assert "UNION ALL SELECT CASE" in sql
    assert "competition ILIKE 'Indian Premier League'" in sql

    listing = _plan("List all teams in IPL")
    list_sql = compile_query_plan(listing.to_dict())
    assert list_sql
    assert "SELECT DISTINCT team" in list_sql
    assert "royal challengers bangalore" in list_sql.lower()
    assert "kings xi punjab" in list_sql.lower()

    sa20 = _plan("List all teams in SA20")
    sa20_sql = compile_query_plan(sa20.to_dict())
    assert sa20_sql
    assert "competition ILIKE 'SA20'" in sa20_sql
    assert "SELECT team1 AS team" in sa20_sql
    assert "CASE WHEN" not in sa20_sql
    assert "Royal Challengers Bengaluru" not in sa20_sql


def test_team_aliases_resolve_to_canonical_franchise_names():
    assert extract_alias("Royal Challengers Bangalore", "teams", competition="Indian Premier League") == "Royal Challengers Bengaluru"
    assert extract_alias("Delhi Daredevils", "teams", competition="Indian Premier League") == "Delhi Capitals"
    assert extract_alias("Kings XI Punjab", "teams", competition="Indian Premier League") == "Punjab Kings"
    assert extract_alias("Pune Warriors India", "teams", competition="Indian Premier League") == "Pune Warriors"


def test_team_answers_use_competition_neutral_labels():
    ipl_count = format_sql_answer(
        {"operation": "team_count", "metric": "distinct_team_names", "competition": "Indian Premier League"},
        {"rows": [{"team_count": 15}], "dataset_scope": "all"},
    )
    assert "15 distinct teams" in ipl_count
    assert "Indian Premier League" in ipl_count
    assert "IPL franchises" not in ipl_count

    sa20_count = format_sql_answer(
        {"operation": "team_count", "metric": "distinct_team_names", "competition": "SA20"},
        {"rows": [{"team_count": 6}], "dataset_scope": "all"},
    )
    assert "6 distinct teams" in sa20_count
    assert "SA20" in sa20_count
    assert "IPL" not in sa20_count

    sa20_list = format_sql_answer(
        {"operation": "team_list", "competition": "SA20"},
        {"rows": [{"team": "Durban's Super Giants"}, {"team": "MI Cape Town"}], "dataset_scope": "all"},
    )
    assert "2 teams" in sa20_list
    assert "SA20" in sa20_list
    assert "Durban's Super Giants" in sa20_list
    assert "MI Cape Town" in sa20_list
    assert "IPL" not in sa20_list


def test_player_appearances_use_batting_and_bowling_and_distinct_match_ids():
    plan = _plan("How many matches has Rohit Sharma played in IPL?")
    assert plan.entity == "RG Sharma"
    sql = compile_query_plan(plan.to_dict())
    assert sql
    assert "COUNT(DISTINCT CAST(dataset_id AS VARCHAR) || ':' || CAST(match_id AS VARCHAR))" in sql
    assert "batter ILIKE 'RG Sharma'" in sql
    assert "bowler ILIKE 'RG Sharma'" in sql


def test_player_economy_rate_is_not_a_global_ranking():
    plan = _plan("What is the economy rate of Jasprit Bumrah in IPL?")
    assert plan.operation == "player_economy_rate"
    assert plan.entity == "JJ Bumrah"
    sql = compile_query_plan(plan.to_dict())
    assert sql
    assert "bowler ILIKE 'JJ Bumrah'" in sql
    assert "bowler_runs_conceded" in sql
    assert "is_legal_delivery" in sql
    assert "GROUP BY bowler" not in sql


def test_alias_map_resolves_names_but_does_not_guess_ambiguous_surname():
    assert extract_alias("Rohit Sharma", "players") == "RG Sharma"
    assert extract_alias("Virat Kohli", "players") == "V Kohli"
    assert extract_alias("Trent Boult", "players") == "TA Boult"
    assert extract_alias("Dwayne Bravo", "players") == "DJ Bravo"
    assert extract_alias("Kumar Sangakkara", "players") == "KC Sangakkara"
    assert extract_alias("Gill", "players") is None
    aliases = load_aliases()
    assert len(aliases["players"]) >= 100
    assert len(aliases["team_aliases_by_competition"]["Indian Premier League"]) >= 10
    assert aliases.get("concept_glossary")


def test_generic_glossary_terms_do_not_route_to_rulebook_retrieval():
    assert _plan("What is a maiden over?").route == "general"
    assert _plan("What is a googly?").route == "general"
    assert _plan("What does R mean in bowling figures?").route == "general"
    assert _plan("What does an appeal mean in cricket?").route == "rag"
    assert _plan("What are the rules for a wide ball?").route == "rag"


def test_context_updates_metric_and_competition_without_stale_filters():
    history = _history("Who is the highest wicket taker in IPL?", [{"player_name": "YS Chahal"}])
    second = _plan("Who is the second highest?", history)
    assert second.operation == "rank_players"
    assert second.metric == "bowler_wickets"
    assert second.competition == "Indian Premier League"
    assert second.rank == 2

    sa20 = _plan("Who is the highest in SA20?", history)
    assert sa20.operation == "rank_players"
    assert sa20.metric == "bowler_wickets"
    assert sa20.competition == "SA20"
    assert sa20.rank == 1


def test_complete_new_sql_questions_do_not_inherit_stale_player_or_metric():
    history = _history("Who scored the most runs in IPL?", [{"player_name": "V Kohli"}])

    second = _plan("Who scored the 2nd highest runs in IPL?", history)
    assert second.operation == "rank_players"
    assert second.metric == "batter_runs"
    assert second.rank == 2
    assert second.entity is None
    assert second.competition == "Indian Premier League"

    rohit = _plan("What are the runs scored by Rohit Sharma?", history)
    assert rohit.operation == "player_runs"
    assert rohit.entity == "RG Sharma"
    assert rohit.competition == "Indian Premier League"


def test_ranking_followups_keep_ranking_semantics_unless_player_is_referenced():
    history = _history("Who scored the most runs in IPL?", [{"player_name": "V Kohli"}])

    wickets = _plan("What about wickets?", history)
    assert wickets.operation == "rank_players"
    assert wickets.metric == "bowler_wickets"
    assert wickets.entity is None
    assert wickets.competition == "Indian Premier League"

    personal_wickets = _plan("What about his wickets?", history)
    assert personal_wickets.operation == "player_wickets"
    assert personal_wickets.entity == "V Kohli"

    second = _plan("Who scored second highest?", history)
    assert second.operation == "rank_players"
    assert second.metric == "batter_runs"
    assert second.rank == 2
    assert second.entity is None


def test_rag_format_only_followup_inherits_topic_and_replaces_format():
    history = _history("What are the rules regarding a wide ball in ODI?")
    plan = _plan("What about T20?", history)
    assert plan.route == "rag"
    assert plan.operation == "document_question"
    assert plan.format == "T20"
    assert "wide ball" in plan.resolved_question.lower()
    assert "t20" in plan.retrieval_query.lower()


def test_context_switches_player_metric_without_losing_entity_or_competition():
    history = _history("Who scored the most runs in IPL?", [{"player_name": "V Kohli"}])
    matches = _plan("How many matches has he played?", history)
    assert matches.operation == "player_matches"
    assert matches.entity == "V Kohli"
    assert matches.competition == "Indian Premier League"

    economy = _plan("What about his economy rate?", history)
    assert economy.operation == "player_economy_rate"
    assert economy.entity == "V Kohli"
    assert economy.competition == "Indian Premier League"


def test_ambiguous_missing_player_or_metric_asks_for_clarification():
    assert _plan("How many matches has the player appeared in?").operation == "clarification"
    assert _plan("What is the second highest?").operation == "clarification"
    assert _plan("Who is the highest in IPL?").operation == "clarification"


def test_ranked_sql_answer_uses_the_actual_player_and_metric_column():
    answer = format_sql_answer(
        {"operation": "rank_players", "metric": "strike_rate", "rank": 1, "limit": 1, "competition": "Indian Premier League"},
        {"rows": [{"player_name": "A Player", "total_runs": 600, "strike_rate": 178.5}], "dataset_scope": "all"},
    )
    assert "A Player" in answer
    assert "178.5" in answer
    assert "600 batting runs" not in answer


def test_player_stat_answer_comes_from_result_values():
    plan = {"operation": "player_runs", "metric": "batter_runs", "entity": "RG Sharma", "competition": "Indian Premier League"}
    a = format_sql_answer(plan, {"rows": [{"total_runs": 123}], "dataset_scope": "all"})
    b = format_sql_answer(plan, {"rows": [{"total_runs": 456}], "dataset_scope": "all"})
    assert "123" in a and "456" in b and a != b


def test_retrieval_query_variants_are_bounded_and_deduplicated_when_dependencies_exist():
    try:
        from backend.services.retrieval import _query_variants
    except ImportError as exc:
        missing_optional = ("qdrant_client", "backend.services.llm")
        if any(module in str(exc) for module in missing_optional):
            import pytest
            pytest.skip("Retrieval integration dependencies are not included in this overlay-only test environment")
        raise
    question = "Can a batter be dismissed from a wide ball?"
    variants = _query_variants(question)
    assert variants[0] == question
    assert len(variants) == len(set(variants))
    assert len(variants) <= 4


def test_natural_language_player_run_question_resolves_rohit_without_routing_to_general():
    plan = _plan("What is the number of runs scored by Rohit Sharma?")
    assert plan.route == "sql"
    assert plan.operation == "player_runs"
    assert plan.metric == "batter_runs"
    assert plan.entity == "RG Sharma"


def test_explicit_second_highest_question_keeps_rank_two_and_no_previous_entity():
    history = _history("Who scored the most runs in IPL?", [{"player_name": "V Kohli"}])
    plan = _plan("Who scored 2nd highest runs in IPL?", history)
    assert plan.operation == "rank_players"
    assert plan.metric == "batter_runs"
    assert plan.rank == 2
    assert plan.entity is None


def test_sa20_wicket_question_does_not_reuse_ipl_or_previous_player():
    history = _history("Who scored the most runs in IPL?", [{"player_name": "V Kohli"}])
    plan = _plan("Who is the highest wicket taker in SA20?", history)
    assert plan.route == "sql"
    assert plan.operation == "rank_players"
    assert plan.metric == "bowler_wickets"
    assert plan.competition == "SA20"
    assert plan.entity is None



def test_standard_overs_answers_are_deterministic():
    from backend.cricket_formats import standard_overs_answer

    answer = standard_overs_answer("How many overs are there in T20 and how many in ODI?")
    assert answer is not None
    assert "T20/T20I: 20 overs per side" in answer
    assert "ODI: 50 overs per side" in answer
    assert "120 legal deliveries" in answer
    assert "300 legal deliveries" in answer

    assert standard_overs_answer("How many overs did Jasprit Bumrah bowl in T20?") is None
