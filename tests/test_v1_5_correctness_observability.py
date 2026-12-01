from __future__ import annotations

import json
import logging

from backend.entities.resolver import resolve_competition, resolve_competitions
from backend.query.answer import format_player_identity_answer, format_sql_answer
from backend.query.compiler import compile_query_plan
from backend.query.planner import build_query_plan
from backend.logging_config import JsonLineFormatter
from backend.observability import bind_log_context


def _plan(question: str, history=None, competitions=None):
    return build_query_plan(
        question,
        history=history,
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=competitions or ["Indian Premier League", "SA20", "Big Bash League", "Regional Super League"],
        allow_dynamic_player_lookup=False,
    )


def test_competition_aliases_are_derived_from_live_inventory():
    live = ["Indian Premier League", "SA20", "Big Bash League", "Regional Super League"]
    assert resolve_competition("IPL", live) == "Indian Premier League"
    assert resolve_competition("SA20", live) == "SA20"
    assert resolve_competition("BBL", live) == "Big Bash League"
    assert resolve_competition("RSL", live) == "Regional Super League"
    assert resolve_competition("not an imported competition", live) is None


def test_team_name_canonicalization_is_competition_scoped():
    ipl = _plan("How many teams are there in IPL?").to_dict()
    ipl_sql = compile_query_plan(ipl)
    assert ipl_sql and "CASE WHEN" in ipl_sql
    assert "Royal Challengers Bengaluru" in ipl_sql

    sa20 = _plan("How many teams are there in SA20?").to_dict()
    sa20_sql = compile_query_plan(sa20)
    assert sa20_sql and "competition ILIKE 'SA20'" in sa20_sql
    assert "CASE WHEN" not in sa20_sql
    assert "Royal Challengers Bengaluru" not in sa20_sql


def test_sa20_answer_cannot_inherit_ipl_labeling():
    answer = format_sql_answer(
        {"operation": "team_count", "competition": "SA20"},
        {"rows": [{"team_count": 6}], "dataset_scope": "all"},
    )
    assert "6 distinct teams" in answer
    assert "SA20" in answer
    assert "IPL" not in answer
    assert "franchises" not in answer


def test_player_identity_comes_from_curated_alias_metadata():
    plan = _plan("Who is RG Sharma?")
    assert plan.route == "general"
    assert plan.operation == "player_identity"
    assert plan.entity == "RG Sharma"
    answer = format_player_identity_answer("RG Sharma")
    assert "Rohit Sharma" in answer
    assert "Hitman" in answer
    assert "curated local player-alias registry" in answer
    assert "queried separately" in answer
    assert "BCCI player profile" in answer
    assert "Mumbai Indians" in answer
    assert "https://live-bccitv.epicon.in/players/6/rohit-sharma" in answer


def test_identity_turn_does_not_erase_previous_competition_context():
    first = _plan("Who scored the most runs in IPL?").to_dict()
    identity = _plan("Who is V Kohli?").to_dict()
    history = [
        {"role": "user", "content": "Who scored the most runs in IPL?"},
        {"role": "assistant", "content": "V Kohli is ranked first", "query_plan": first, "rows": [{"player_name": "V Kohli"}]},
        {"role": "user", "content": "Who is V Kohli?"},
        {"role": "assistant", "content": "V Kohli is Virat Kohli", "query_plan": identity},
    ]
    followup = _plan("What about the second-highest scorer?", history)
    assert followup.route == "sql"
    assert followup.operation == "rank_players"
    assert followup.metric == "batter_runs"
    assert followup.rank == 2
    assert followup.competition == "Indian Premier League"
    assert followup.context_used is True


def test_logging_formatter_emits_one_correlated_json_record():
    record = logging.LogRecord("cricket.chat", logging.INFO, __file__, 10, "CHAT_COMPLETE", (), None)
    record.event_name = "CHAT_COMPLETE"
    record.event_fields = {"route": "sql", "competition": "SA20", "rows": 6}
    with bind_log_context(request_id="req-123", conversation_id="conv-456", mode="quick"):
        from backend.logging_config import RequestContextFilter
        RequestContextFilter().filter(record)
    rendered = JsonLineFormatter().format(record)
    payload = json.loads(rendered)
    assert payload["event"] == "CHAT_COMPLETE"
    assert payload["request_id"] == "req-123"
    assert payload["conversation_id"] == "conv-456"
    assert payload["mode"] == "quick"
    assert payload["competition"] == "SA20"
    assert payload["rows"] == 6


def test_wide_dismissal_answer_uses_only_explicit_exceptions_from_clause_22_9():
    from backend.rag_answer import _render_wide_dismissal_from_evidence

    section = "22.9 Out from a Wide"
    content = (
        "22.9 Out from a Wide. When Wide ball has been called, neither batter shall be out "
        "under any of the Playing Conditions except clause 35 (Hit wicket), clause 37 "
        "(Obstructing the field), clause 38 (Run out) or clause 39 (Stumped)."
    )
    sources = [
        {"filename": "ODI.pdf", "page_number": 39, "section": section, "content": content, "requested_format": "ODI"},
        {"filename": "T20.pdf", "page_number": 40, "section": section, "content": content, "requested_format": "T20"},
    ]
    answer = _render_wide_dismissal_from_evidence("Can a batter be dismissed from a wide ball?", sources)
    assert answer is not None
    assert "Yes, but only" in answer
    assert "Hit wicket" in answer and "Obstructing the field" in answer
    assert "Run out" in answer and "Stumped" in answer
    assert "neither batter may be out in any other way" in answer
    assert "ODI.pdf, page 39" in answer
    assert "T20.pdf, page 40" in answer


def test_format_comparison_extracts_bowler_limits_separately_for_each_format():
    from backend.rag_answer import _render_format_comparison_from_evidence, validate_rag_answer

    sources = []
    for fmt, filename, page, overs, per_bowler, rate in [
        ("ODI", "ODI.pdf", 23, 50, 10, "14.28"),
        ("T20", "T20.pdf", 24, 20, 4, "14.11"),
    ]:
        sources.extend([
            {"filename": filename, "page_number": page - 3, "section": "13.6 Duration of match",
             "content": f"each innings being limited to a maximum of {overs} overs.", "requested_format": fmt},
            {"filename": filename, "page_number": page, "section": "13.9 Number of overs per bowler",
             "content": f"No bowler shall bowl more than {per_bowler} overs in an innings.", "requested_format": fmt},
            {"filename": filename, "page_number": page - 1, "section": "13.7.2 Delayed or interrupted matches",
             "content": f"the number of overs shall be reduced at a rate of {rate} overs per hour.", "requested_format": fmt},
        ])
    question = "Are there differences between ODI and T20 playing conditions?"
    answer = _render_format_comparison_from_evidence(question, sources)
    assert answer is not None
    assert "ODI — **10 overs**" in answer
    assert "T20 — **4 overs**" in answer
    assert "ODI — **50 overs per side**" in answer
    assert "T20 — **20 overs per side**" in answer
    valid, reason = validate_rag_answer(question, answer, sources)
    assert valid, reason


def test_all_named_competitions_are_resolved_from_live_inventory():
    live = ["Indian Premier League", "SA20", "Big Bash League"]
    assert resolve_competitions("SA20 is different from IPL", live) == [
        "SA20", "Indian Premier League"
    ]


def test_competition_distinction_is_a_deterministic_registry_operation():
    plan = _plan("SA20 is different from IPL")
    assert plan.route == "general"
    assert plan.operation == "competition_distinction"
    assert plan.filters["competitions"] == ["SA20", "Indian Premier League"]
    assert plan.parser == "live_competition_registry"


def test_dataset_inventory_and_capability_questions_do_not_require_llm():
    inventory = _plan("what all dataset do you have?")
    assert inventory.route == "general"
    assert inventory.operation == "dataset_inventory"
    assert inventory.parser == "imported_dataset_registry"

    capabilities = _plan("Hey, what all can you do?")
    assert capabilities.route == "general"
    assert capabilities.operation == "capability_question"
    assert capabilities.parser == "deterministic_capabilities"


def test_rag_validator_does_not_accept_numeric_claim_from_unrelated_chunk():
    from backend.rag_answer import validate_rag_answer

    sources = [
        {
            "filename": "ODI.pdf", "page_number": 23,
            "section": "13.9 Number of overs per bowler",
            "content": "No bowler shall bowl more than 10 overs in an innings.",
            "requested_format": "ODI",
        },
        {
            "filename": "ODI.pdf", "page_number": 50,
            "section": "Example of five overs",
            "content": "An unrelated example mentions 5 overs.",
            "requested_format": "ODI",
        },
    ]
    answer = (
        "A bowler may bowl no more than 5 overs. "
        "[ODI.pdf, page 23, 13.9 Number of overs per bowler]"
    )
    valid, reason = validate_rag_answer("How many overs can a bowler bowl in ODI?", answer, sources)
    assert not valid
    assert reason == "unsupported_numeric_claim_5"


def test_multi_competition_statistics_request_is_not_silently_scoped_to_first():
    plan = _plan("How many teams are there in IPL and SA20?")
    assert plan.route == "general"
    assert plan.operation == "clarification"
    assert plan.parser == "multi_competition_scope_guard"
    assert "Which one should I query?" in plan.clarification


def test_single_format_bowler_quota_answer_uses_clause_13_9():
    from backend.rag_answer import render_deterministic_rag_answer, validate_rag_answer

    sources = [{
        "filename": "T20.pdf", "page_number": 24,
        "section": "13.9 Number of overs per bowler",
        "content": "No bowler shall bowl more than 4 overs in an innings.",
        "requested_format": "T20",
    }]
    question = "How many overs can a bowler bowl in T20?"
    answer = render_deterministic_rag_answer(question, sources)
    assert answer is not None
    assert "4 overs in an innings" in answer
    valid, reason = validate_rag_answer(question, answer, sources)
    assert valid, reason


def test_sa20_team_list_answer_is_not_described_as_ipl_franchises():
    answer = format_sql_answer(
        {"operation": "team_list", "competition": "SA20"},
        {"rows": [{"team": name} for name in [
            "Durban's Super Giants", "Joburg Super Kings", "MI Cape Town",
            "Paarl Royals", "Pretoria Capitals", "Sunrisers Eastern Cape",
        ]], "dataset_scope": "all"},
    )
    assert "6 teams" in answer
    assert "SA20" in answer
    assert "IPL" not in answer
    assert "franchises" not in answer


def test_unregistered_competition_uses_raw_team_labels_without_ipl_mapping():
    bbl = _plan("How many teams are there in BBL?").to_dict()
    sql = compile_query_plan(bbl)
    assert bbl["competition"] == "Big Bash League"
    assert sql and "competition ILIKE 'Big Bash League'" in sql
    assert "CASE WHEN" not in sql


def test_team_identity_is_discovered_from_live_competition_catalogue(monkeypatch):
    import sys
    import types
    from unittest.mock import Mock
    from backend.query.compiler import compile_query_plan

    fake_store = types.ModuleType("backend.services.dataset_store")
    fake_store.team_catalog = Mock(return_value=["Durban's Super Giants", "Joburg Super Kings"])
    monkeypatch.setitem(sys.modules, "backend.services.dataset_store", fake_store)
    plan = build_query_plan(
        "How many wins have Durban's Super Giants had in SA20?",
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=["Indian Premier League", "SA20"],
        allow_dynamic_player_lookup=False,
        dataset_scope="all",
    )
    assert plan.route == "sql"
    assert plan.operation == "team_wins"
    assert plan.entity_type == "team"
    assert plan.entity == "Durban's Super Giants"
    assert plan.competition == "SA20"
    assert plan.filters["entity_resolution"] == "imported_team_catalogue"
    sql = compile_query_plan(plan.to_dict())
    assert sql and "winner ILIKE '%Durban''s Super Giants%'" in sql
    fake_store.team_catalog.assert_called_once_with(competition="SA20", dataset_scope="all")

def test_team_entity_lookup_does_not_scan_catalogue_for_team_inventory_question(monkeypatch):
    import sys
    import types
    from unittest.mock import Mock

    fake_store = types.ModuleType("backend.services.dataset_store")
    fake_store.team_catalog = Mock(return_value=[])
    monkeypatch.setitem(sys.modules, "backend.services.dataset_store", fake_store)
    plan = build_query_plan(
        "How many teams are there in SA20?",
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=["Indian Premier League", "SA20"],
        allow_dynamic_player_lookup=False,
    )
    assert plan.operation == "team_count"
    fake_store.team_catalog.assert_not_called()



def test_team_aliases_are_not_resolved_without_competition_scope():
    from backend.entities.resolver import extract_alias

    assert extract_alias("RCB", "teams") is None
    assert extract_alias("RCB", "teams", competition="Indian Premier League") == "Royal Challengers Bengaluru"


def test_ipl_team_win_query_uses_only_ipl_alias_normalization():
    plan = _plan("How many wins for RCB in IPL?").to_dict()
    assert plan["entity"] == "Royal Challengers Bengaluru"
    sql = compile_query_plan(plan)
    assert sql and "Royal Challengers Bengaluru" in sql
    assert "competition ILIKE 'Indian Premier League'" in sql
    assert "winner ILIKE" not in sql


def test_unconfigured_future_competition_uses_live_source_team_names(monkeypatch):
    import sys
    import types
    from unittest.mock import Mock

    fake_store = types.ModuleType("backend.services.dataset_store")
    fake_store.team_catalog = Mock(return_value=["Perth Scorchers", "Sydney Sixers"])
    monkeypatch.setitem(sys.modules, "backend.services.dataset_store", fake_store)
    plan = build_query_plan(
        "How many wins for Perth Scorchers in Big Bash League?",
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=["Big Bash League", "SA20"],
        allow_dynamic_player_lookup=False,
        dataset_scope="all",
    )
    assert plan.operation == "team_wins"
    assert plan.competition == "Big Bash League"
    assert plan.entity == "Perth Scorchers"
    assert plan.filters["entity_resolution"] == "imported_team_catalogue"
    fake_store.team_catalog.assert_called_once_with(competition="Big Bash League", dataset_scope="all")
