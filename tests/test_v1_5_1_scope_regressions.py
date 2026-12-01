from __future__ import annotations

from backend.query.answer import format_sql_answer
from backend.query.planner import build_query_plan


AVAILABLE = ["Indian Premier League", "SA20"]


def _plan(question: str, history=None, available=None):
    return build_query_plan(
        question,
        history=history,
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=available or AVAILABLE,
        allow_dynamic_player_lookup=False,
    )


def test_unknown_league_name_is_not_queried_as_all_competitions():
    plan = _plan("How many teams are there in Big Bash League?")
    assert plan.route == "general"
    assert plan.operation == "clarification"
    assert plan.parser == "unavailable_competition_scope"
    assert plan.competition is None
    assert plan.filters["requested_competition"] == "Big Bash League"
    assert "Indian Premier League" in plan.clarification
    assert "SA20" in plan.clarification
    assert "won't substitute another competition" in plan.clarification


def test_unknown_explicit_competition_cannot_inherit_previous_sa20_scope():
    prior = _plan("How many teams are there in SA20?").to_dict()
    history = [
        {"role": "user", "content": "How many teams are there in SA20?"},
        {
            "role": "assistant",
            "content": "There are 6 teams in SA20.",
            "query_plan": prior,
            "sql": "SELECT COUNT(DISTINCT team) FROM matches WHERE competition = 'SA20'",
            "rows": [{"team_count": 6}],
        },
    ]
    plan = _plan("How many teams are there in Big Bash League?", history)
    assert plan.parser == "unavailable_competition_scope"
    assert plan.competition is None
    assert plan.filters["requested_competition"] == "Big Bash League"
    assert "SA20" not in (plan.resolved_question or "")


def test_unknown_competition_followup_does_not_reuse_prior_competition_inventory_query():
    history = [
        {"role": "user", "content": "Which tournaments are represented in the data?"},
        {
            "role": "assistant",
            "content": "The imported competitions are IPL and SA20.",
            "query_plan": {
                "original_question": "Which tournaments are represented in the data?",
                "resolved_question": "List the competitions represented in the imported match data.",
                "route": "sql",
                "operation": "competition_list",
                "metric": "match_count_by_competition",
                "competition": None,
                "filters": {"competition": None},
            },
            "sql": "SELECT competition, COUNT(*) FROM matches GROUP BY competition",
            "rows": [
                {"competition": "Indian Premier League", "match_count": 1243},
                {"competition": "SA20", "match_count": 130},
            ],
        },
    ]
    plan = _plan("What about Big Bash League?", history)
    assert plan.parser == "unavailable_competition_scope"
    assert plan.operation == "clarification"
    assert plan.filters["requested_competition"] == "Big Bash League"


def test_new_imported_competition_is_automatically_recognized_without_code_changes():
    live = [*AVAILABLE, "Big Bash League"]
    plan = _plan("How many teams are there in Big Bash League?", available=live)
    assert plan.route == "sql"
    assert plan.operation == "team_count"
    assert plan.competition == "Big Bash League"
    assert plan.parser != "unavailable_competition_scope"


def test_team_list_answer_labels_the_rows_as_distinct_team_names():
    answer = format_sql_answer(
        {"operation": "team_list", "competition": "SA20"},
        {
            "dataset_scope": "all",
            "rows": [{"team": "Durban's Super Giants"}, {"team": "MI Cape Town"}],
        },
    )
    assert "2 distinct team names" in answer
    assert "Durban's Super Giants" in answer
    assert "MI Cape Town" in answer
    assert "SA20" in answer


def test_mixed_supported_and_unsupported_competitions_do_not_select_supported_one():
    plan = _plan("How many teams are there in SA20 and Big Bash League?")
    assert plan.route == "general"
    assert plan.operation == "clarification"
    assert plan.parser == "unavailable_competition_scope"
    assert plan.filters["requested_competition"] == "Big Bash League"
