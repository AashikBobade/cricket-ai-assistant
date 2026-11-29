"""Regression tests for franchise canonicalization and standard-overs wording."""

from backend.cricket_formats import standard_overs_answer
from backend.query.compiler import compile_query_plan


def test_team_count_and_list_compile_historical_aliases_to_canonical_franchises():
    plan = {
        "operation": "team_count",
        "competition": "Indian Premier League",
        "season": None,
        "format": None,
    }
    count_sql = compile_query_plan(plan)
    assert count_sql is not None
    assert "SELECT CASE" in count_sql
    assert "THEN 'Royal Challengers Bengaluru'" in count_sql
    assert "THEN 'Delhi Capitals'" in count_sql
    assert "THEN 'Punjab Kings'" in count_sql
    assert "UNION ALL SELECT CASE" in count_sql
    assert "competition ILIKE 'Indian Premier League'" in count_sql

    list_sql = compile_query_plan({**plan, "operation": "team_list"})
    assert list_sql is not None
    assert "SELECT DISTINCT team" in list_sql
    # The aliases appear as matchable CASE inputs; query output is canonical.
    assert "royal challengers bangalore" in list_sql.lower()
    assert "kings xi punjab" in list_sql.lower()


def test_standard_overs_answer_mentions_reduction_for_interruptions():
    answer = standard_overs_answer("How many overs are there in T20 and how many in ODI?")
    assert answer is not None
    assert "T20/T20I: 20 overs per side" in answer
    assert "ODI: 50 overs per side" in answer
    assert "120 legal deliveries" in answer
    assert "300 legal deliveries" in answer
    assert "interruptions" in answer.lower()
