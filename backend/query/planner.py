"""Common query planner for Cricket AI.

The deterministic layer extracts explicit slots and known operations. Ambiguous or
unsupported requests can be classified by the local LLM into the same schema; they
are never answered by the planner itself.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from backend.cricket_formats import detect_requested_formats, is_standard_overs_question
from backend.entities.resolver import (
    expand_terminology,
    extract_alias,
    extract_player_from_question,
    normalize_key,
    resolve_competition,
    load_aliases,
)
from backend.query.models import QueryPlan

logger = logging.getLogger("cricket.planner")

_RULE_MARKERS = (
    "rule", "rules", "law", "laws", "playing condition", "appeal", "how's that", "wide",
    "hows that", "dismissal", "lbw", "no ball", "no-ball", "wide ball", "free hit",
    "powerplay", "drs", "review", "maiden over", "duck", "yorker", "googly",
)
_SQL_MARKERS = (
    "how many", "count", "number of", "total", "most", "highest", "lowest",
    "top ", "runs", "wickets", "strike rate", "economy", "matches played",
    "match count", "wins", "team", "teams", "competition", "tournament", "scored",
)


def _available_competitions() -> list[str]:
    try:
        from backend import db
        return sorted({
            str(value)
            for item in db.list_datasets()
            for value in item.get("competitions", [])
            if str(value).strip()
        })
    except Exception:
        logger.debug("COMPETITION_REGISTRY_UNAVAILABLE", exc_info=True)
        return []


def _extract_season(text: str) -> str | None:
    match = re.search(r"\b(?:season\s*)?((?:19|20)\d{2}(?:\s*[/\-]\s*\d{2,4})?)\b", text, re.I)
    return re.sub(r"\s+", "", match.group(1)) if match else None


def _extract_rank(text: str) -> int | None:
    """Extract ordinal position; numeric ordinals must precede generic 'highest'."""
    numeric = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\b", text, re.I)
    if numeric:
        return max(1, int(numeric.group(1)))
    normalized = normalize_key(text)
    ordinal_words = {
        "second": 2, "runner up": 2, "third": 3, "fourth": 4,
        "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10,
        "first": 1, "top": 1, "highest": 1, "most": 1,
    }
    for phrase, value in ordinal_words.items():
        if re.search(rf"\b{re.escape(phrase)}\b", normalized):
            return value
    return None


def _extract_limit(text: str) -> int | None:
    match = re.search(r"\b(?:top|first|list)\s+(\d{1,2})\b", text, re.I)
    if not match:
        match = re.search(r"\btop\s+(one|two|three|four|five|six|seven|eight|nine|ten)\b", text, re.I)
    if not match:
        return None
    token = match.group(1).lower()
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    return int(token) if token.isdigit() else words.get(token)


def _is_list_request(text: str) -> bool:
    return bool(re.search(r"\b(list|show|name|names|give me|tell me|which are|what are)\b", text, re.I))


def _is_scorecard_abbreviation_question(text: str) -> bool:
    """Recognize questions that ask for abbreviation meanings, not rule passages."""
    normalized = normalize_key(text)
    if not re.search(r"\b(what does|what is|meaning of|stands for|define)\b", normalized):
        return False
    context = bool(re.search(r"\b(scorecard|batting figures|bowling figures|dismissal entry|dismissal notation|extras|figures)\b", normalized))
    if not context:
        return False
    abbreviations = load_aliases().get("scorecard_abbreviations", {})
    for abbreviation in abbreviations:
        token = normalize_key(abbreviation)
        if token and re.search(rf"\b{re.escape(token)}\b", normalized):
            return True
    return False


def _is_glossary_definition_question(text: str) -> bool:
    """Route generic glossary definitions to the glossary-aware general responder.

    Rule-specific wording remains in RAG so official clauses are retrieved rather
    than replaced by a generic definition.
    """
    normalized = normalize_key(text)
    if not re.search(r"\b(what is|what are|what does|meaning of|define|explain)\b", normalized):
        return False
    if re.search(r"\b(rule|rules|law|laws|clause|playing conditions|dismissal|out|penalty|appeal|lbw|no ball|wide ball|free hit|powerplay|review|drs)\b", normalized):
        return False
    glossary = load_aliases().get("concept_glossary", {})
    for canonical, item in glossary.items():
        aliases = item.get("aliases", []) if isinstance(item, dict) else []
        for alias in [canonical, *aliases]:
            key = normalize_key(str(alias))
            if key and f" {key} " in f" {normalized} ":
                return True
    return False


def _has_rule_intent(text: str) -> bool:
    normalized = normalize_key(text)
    if any(normalize_key(marker) in normalized for marker in _RULE_MARKERS):
        return True
    return any(
        normalize_key(alias) in normalized
        for alias in load_aliases().get("terms", {})
        if normalize_key(alias)
    )


def _build_rule_query(question: str, resolved_terms: list[str]) -> str:
    pieces = [question]
    pieces.extend(resolved_terms[1:])
    return " ".join(dict.fromkeys(piece for piece in pieces if piece))


def parse_question(
    question: str,
    *,
    available_competitions: list[str] | None = None,
    allow_dynamic_player_lookup: bool = True,
) -> QueryPlan:
    """Extract the explicit intent, entities, metrics and filters from one question."""
    text = question.strip()
    lowered = text.casefold()
    normalized = normalize_key(text)
    competition = resolve_competition(text, available_competitions or _available_competitions())
    formats = detect_requested_formats(text)
    format_value = formats[0] if len(formats) == 1 else None
    season = _extract_season(text)
    rank = _extract_rank(text) or 1
    limit = _extract_limit(text) or 1
    player = extract_player_from_question(text) if allow_dynamic_player_lookup else None
    if player is None and not allow_dynamic_player_lookup:
        canonical = extract_alias(text, "players")
        player = {"canonical_name": canonical, "matched_by": "alias", "confidence": 1.0} if canonical else None
    player_name = player.get("canonical_name") if player else None
    team = extract_alias(text, "teams")

    plan = QueryPlan(
        original_question=text,
        resolved_question=text,
        competition=competition,
        format=format_value,
        season=season,
        rank=rank,
        limit=limit,
        sort_direction=("asc" if re.search(r"\b(best|lowest|least)\b", normalized) else "desc"),
        entity_type="player" if player_name else ("team" if team else None),
        entity=player_name or team,
        retrieval_query=text,
        retrieval_terms=[],
        confidence=0.5,
    )

    # Standard scheduled overs are a playing-condition fact, not an SQL average.
    if is_standard_overs_question(text):
        plan.route, plan.operation = "rag", "document_question"
        plan.confidence = 0.95
        plan.retrieval_terms = expand_terminology(text)
        plan.retrieval_query = _build_rule_query(text, plan.retrieval_terms)
        return plan

    # Statistical operations take precedence over incidental terms such as "rules".
    asks_player_team = bool(
        player_name and re.search(r"\b(team|franchise)\b", normalized)
        and re.search(r"\b(play|played|belong|represent|from|for)\b", normalized)
    )
    asks_player_matches = bool(
        player_name and re.search(r"\b(matches|games|appearances)\b", normalized)
        and re.search(r"\b(played|play|appearances|appeared|how many|count|number)\b", normalized)
    )
    asks_player_runs = bool(
        player_name and re.search(r"\b(run|runs|score|scored|scoring)\b", normalized)
        and not re.search(r"\b(team runs|innings runs|total team runs)\b", normalized)
    )
    asks_player_wickets = bool(
        player_name and re.search(r"\b(wicket|wickets)\b", normalized)
        and re.search(r"\b(took|take|taken|takes|taking|claimed|bowled|total|how many|number|scored)\b", normalized)
    )
    asks_player_strike_rate = bool(
        player_name and re.search(r"\bstrike rate\b", normalized)
    )
    asks_player_economy_rate = bool(player_name and re.search(r"\beconomy(?: rate)?\b", normalized))

    if asks_player_team:
        plan.route, plan.operation, plan.metric = "sql", "player_teams", "team_appearances"
        plan.group_by, plan.confidence = "team", 0.99
    elif asks_player_matches:
        plan.route, plan.operation, plan.metric = "sql", "player_matches", "matches_played"
        plan.confidence = 0.98
    elif asks_player_runs:
        plan.route, plan.operation, plan.metric = "sql", "player_runs", "batter_runs"
        plan.group_by, plan.confidence = None, 0.99
    elif asks_player_wickets:
        plan.route, plan.operation, plan.metric = "sql", "player_wickets", "bowler_wickets"
        plan.confidence = 0.98
    elif asks_player_strike_rate:
        plan.route, plan.operation, plan.metric = "sql", "player_strike_rate", "strike_rate"
        plan.confidence = 0.98
    elif asks_player_economy_rate:
        plan.route, plan.operation, plan.metric = "sql", "player_economy_rate", "economy_rate"
        plan.confidence = 0.98
    else:
        asks_teams = bool(re.search(r"\b(team|teams|franchise|franchises)\b", normalized))
        asks_team_count = asks_teams and bool(re.search(r"\b(how many|count|number of|total)\b", normalized))
        asks_team_list = asks_teams and _is_list_request(text)
        asks_competitions = bool(
            re.search(r"\b(tournaments?|competitions?)\b", normalized)
            and re.search(r"\b(list|show|which|what are|represented|available|dataset|imported|competition names)\b", normalized)
            and not re.search(r"\b(who|player|team|side|topped|leader|highest|most)\b", normalized)
        )
        asks_match_count = bool(
            re.search(r"\b(how many|count|number of|total)\b.*\b(matches|games)\b", normalized)
            or re.search(r"\b(total matches|match count)\b", normalized)
        )
        asks_team_wins = bool(
            re.search(r"\b(team|side|which side|which team|who)\b.*\b(win|wins|won)\b", normalized)
            or re.search(r"\bmost wins\b", normalized)
        )
        # Require an explicit player noun or pronoun before asking which player
        # the user means. The verb "played" alone is not evidence of a player
        # subject: passive dataset questions such as "How many matches were
        # played in IPL?" must reach the general match_count rule below.
        asks_player_matches_without_entity = bool(
            re.search(r"\b(matches|games|appearances)\b", normalized)
            and re.search(r"\b(player|batter|batsman|he|she|they|his|her|their)\b", normalized)
            and not player_name
        )
        asks_player_team_without_entity = bool(
            re.search(r"\b(team|franchise|club)\b", normalized)
            and re.search(r"\b(player|he|she|they|his|her|their|that player)\b", normalized)
            and not player_name
        )
        asks_rank = bool(
            re.search(r"\b(top|highest|most|best|lowest|least|second|third|fourth|fifth|\d+(?:st|nd|rd|th))\b", normalized)
            and re.search(r"\b(runs?|scorers?|batters?|batsmen|wickets?|wicket takers?|bowling|strike rate|economy)\b", normalized)
        )
        asks_runs = bool(re.search(r"\b(run|runs|scorer|scorers|batting)\b", normalized))
        asks_wickets = bool(re.search(r"\b(wicket|wickets|bowling)\b", normalized))
        asks_strike_rate = "strike rate" in normalized or "strike_rate" in lowered
        asks_economy = "economy" in normalized

        if asks_team_list:
            plan.route, plan.operation, plan.metric, plan.group_by = "sql", "team_list", "team_names", "team"
            plan.confidence = 0.97
        elif asks_team_count:
            plan.route, plan.operation, plan.metric = "sql", "team_count", "distinct_team_names"
            plan.confidence = 0.97
        elif asks_competitions:
            plan.route, plan.operation, plan.metric = "sql", "competition_list", "match_count_by_competition"
            plan.confidence = 0.95
        elif asks_team_wins:
            plan.route, plan.operation, plan.metric = "sql", "team_wins", "wins"
            plan.group_by, plan.confidence = "winner", 0.94
        elif asks_player_matches_without_entity or asks_player_team_without_entity:
            plan.route, plan.operation = "general", "clarification"
            plan.clarification = "Which player do you mean? Please provide the player's name or continue the conversation that identified them."
            plan.confidence = 0.99
        elif asks_match_count:
            plan.route, plan.operation, plan.metric = "sql", "match_count", "matches"
            plan.confidence = 0.95
        elif asks_rank and (asks_runs or asks_wickets):
            metric = "bowler_wickets" if asks_wickets and not asks_runs else "batter_runs"
            plan.route, plan.operation, plan.metric = "sql", "rank_players", metric
            plan.group_by = "bowler" if metric == "bowler_wickets" else "batter"
            plan.limit = max(1, min(limit, 50))
            plan.rank = max(1, min(rank, 100))
            plan.sort_direction = "asc" if re.search(r"\b(lowest|least)\b", normalized) else "desc"
            plan.confidence = 0.94
        elif asks_strike_rate and asks_rank:
            plan.route, plan.operation, plan.metric = "sql", "rank_players", "strike_rate"
            plan.group_by, plan.limit, plan.confidence = "batter", max(1, min(limit, 50)), 0.90
            plan.sort_direction = "asc" if re.search(r"\b(lowest|least)\b", normalized) else "desc"
        elif asks_economy and asks_rank:
            plan.route, plan.operation, plan.metric = "sql", "rank_players", "economy_rate"
            plan.group_by, plan.limit, plan.confidence = "bowler", max(1, min(limit, 50)), 0.90
            plan.sort_direction = "asc" if re.search(r"\b(best|lowest|least)\b", normalized) else "desc"
        elif player_name and (asks_runs or asks_wickets):
            plan.route, plan.operation = "sql", "player_runs" if asks_runs else "player_wickets"
            plan.metric = "batter_runs" if asks_runs else "bowler_wickets"
            plan.confidence = 0.90
        elif _is_scorecard_abbreviation_question(text) or _is_glossary_definition_question(text):
            plan.route, plan.operation = "general", "concept_question"
            plan.confidence = 0.96
        elif _has_rule_intent(text):
            plan.route, plan.operation = "rag", "document_question"
            plan.confidence = 0.93
        elif (asks_strike_rate or asks_economy) and any(marker in normalized for marker in ("what is", "what does", "meaning", "explain", "define", "how is")):
            plan.route, plan.operation = "general", "concept_question"
            plan.confidence = 0.78
        else:
            rank_language = bool(re.search(r"\b(top|highest|most|best|lowest|least|first|second|third|fourth|fifth|topped|leader|ranking|\d+(?:st|nd|rd|th))\b", normalized))
            metric_language = asks_runs or asks_wickets or asks_strike_rate or asks_economy or bool(re.search(r"\b(matches|games|appearances)\b", normalized))
            player_metric_language = bool(
                metric_language and re.search(r"\b(runs?|wickets?|matches|games|strike rate|economy)\b", normalized)
            )
            if rank_language and not metric_language:
                plan.route, plan.operation = "general", "clarification"
                plan.clarification = "Which statistic should I rank by—batting runs, bowler-credited wickets, strike rate, economy rate, wins, or another metric?"
                plan.confidence = 0.98
            elif player_metric_language and not player_name and re.search(r"\b(by|for|did|has|have|played|scored|taken)\b", normalized):
                plan.route, plan.operation = "general", "clarification"
                plan.clarification = "Which player should I look up? Please provide the player's full name or scorecard name so I can resolve it against the imported data."
                plan.confidence = 0.98
            elif re.search(r"\b(he|she|they|him|her|them|his|hers|their)\b", normalized) and re.search(r"\b(matches|games|runs|wickets|team)\b", normalized):
                plan.route, plan.operation = "general", "clarification"
                plan.clarification = "Who does that reference refer to? Please name the player or ask within the conversation that established the player."
                plan.confidence = 0.98
            elif any(marker in normalized for marker in ("what is", "what does", "meaning", "explain", "define")):
                plan.route, plan.operation = "general", "concept_question"
                plan.confidence = 0.62
            else:
                plan.route, plan.operation = "general", "general_question"
                plan.confidence = 0.35

    if plan.route == "rag":
        expansions = expand_terminology(text)
        plan.retrieval_terms = expansions
        plan.retrieval_query = _build_rule_query(text, expansions)

    if plan.route == "sql":
        plan.filters = {
            "competition": competition,
            "format": format_value,
            "season": season,
        }

    if plan.entity_type == "player" and player:
        plan.filters["entity_resolution"] = player.get("matched_by")

    return plan


def _previous_plan(history: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    for item in reversed(history or []):
        plan = item.get("query_plan")
        if isinstance(plan, dict) and plan.get("route"):
            return plan
    return None


def _previous_result_entity(history: list[dict[str, Any]] | None) -> str | None:
    for item in reversed(history or []):
        if item.get("role") != "assistant":
            continue
        for row in item.get("rows") or []:
            for key in ("player_name", "batter", "bowler", "player"):
                if row.get(key):
                    return str(row[key])
    return None


def _merge_followup(current: QueryPlan, question: str, history: list[dict[str, Any]] | None) -> QueryPlan:
    previous = _previous_plan(history)
    if not previous:
        # Legacy conversations predate persisted plans; infer the last query shape.
        prior_user = next((str(item.get("content", "")) for item in reversed(history or []) if item.get("role") == "user"), "")
        prior_assistant = next((item for item in reversed(history or []) if item.get("role") == "assistant" and item.get("sql")), None)
        if not prior_user or not prior_assistant:
            return current
        previous = parse_question(prior_user, allow_dynamic_player_lookup=False).to_dict()

    normalized = normalize_key(question)
    target_formats = detect_requested_formats(question)
    prior_question = str(previous.get("resolved_question") or previous.get("original_question") or "")
    prior_formats = detect_requested_formats(prior_question)
    same_as_format = bool(re.search(r"\b(same as|the same|same in|does it match|are they the same|compare|how does|difference)\b", normalized))
    if same_as_format and target_formats and prior_formats:
        target_format = target_formats[-1]
        if target_format not in prior_formats:
            all_formats = list(dict.fromkeys([*prior_formats, target_format]))
            topic = re.sub(r"\b(?:in|for)\s+(?:the\s+)?(?:ODI|ODIs|one[- ]day(?: international)?|T20I?s?|twenty[- ]20|Test(?: cricket)?)\b", "", prior_question, flags=re.I).strip(" ?.")
            resolved = (
                f"Compare the relevant playing conditions for {topic} across "
                f"{' and '.join(all_formats)}. Explain which provisions are the same or different "
                "and keep evidence from each format separate."
            )
            merged_compare = current.to_dict()
            merged_compare.update({
                "original_question": current.original_question,
                "resolved_question": resolved,
                "route": "rag",
                "operation": "document_question",
                "metric": previous.get("metric"),
                "format": None,
                "retrieval_query": resolved,
                "retrieval_terms": expand_terminology(resolved),
                "context_used": True,
                "parser": "context_compare",
                "confidence": 0.92,
            })
            return QueryPlan.from_dict(merged_compare)

    # A fully recognized SQL question starts a new operation. Carry forward only
    # omitted scope fields (competition/format/season); never carry a previous
    # player entity or metric over an explicit new ranking or player request.
    sql_operations = {
        "player_runs", "player_wickets", "player_matches", "player_teams",
        "player_strike_rate", "player_economy_rate", "rank_players",
        "team_count", "team_list", "team_wins", "match_count", "competition_list",
    }
    is_rank_window_followup = bool(
        previous.get("operation") == "rank_players"
        and _extract_limit(question) is not None
        and (
            re.search(r"\b(instead|it|make)\b", normalized)
            or not re.search(r"\b(runs?|wickets?|strike rate|economy|scorers?|bowlers?|batters?)\b", normalized)
        )
    )
    if current.route == "sql" and current.operation in sql_operations and not is_rank_window_followup:
        merged_sql = current.to_dict()
        inherited = False
        for key in ("competition", "format", "season"):
            if not merged_sql.get(key) and previous.get(key):
                merged_sql[key] = previous[key]
                inherited = True
        if inherited:
            merged_sql["context_used"] = True
            merged_sql["parser"] = "context_scope_merge"
            merged_sql["resolved_question"] = _render_resolved_question(merged_sql, question)
            merged_sql["filters"] = {
                **(merged_sql.get("filters") or {}),
                "competition": merged_sql.get("competition"),
                "format": merged_sql.get("format"),
                "season": merged_sql.get("season"),
            }
            return QueryPlan.from_dict(merged_sql)
        return current

    # A format-only follow-up inherits the previous rule topic but replaces its
    # format. This is not a comparison unless the user explicitly asks whether
    # the rules are the same/different.
    if (
        previous.get("route") == "rag"
        and current.format
        and current.operation in {"general_question", "concept_question", "clarification"}
        and not _has_rule_intent(question)
    ):
        topic = str(previous.get("resolved_question") or prior_question).strip(" ?.")
        topic = re.sub(r"\b(?:in|for)\s+(?:the\s+)?(?:ODI|ODIs|one[- ]day(?: international)?|T20I?s?|twenty[- ]20|Test(?: cricket)?)\b", "", topic, flags=re.I).strip(" ?.")
        resolved = f"{topic} in {current.format} playing conditions."
        merged_rag = current.to_dict()
        merged_rag.update({
            "resolved_question": resolved,
            "route": "rag",
            "operation": "document_question",
            "retrieval_query": resolved,
            "retrieval_terms": expand_terminology(resolved),
            "context_used": True,
            "parser": "context_format_switch",
            "confidence": 0.9,
        })
        return QueryPlan.from_dict(merged_rag)

    is_fragment = len(normalized.split()) <= 10 and bool(
        re.search(r"\b(what about|and|also|instead|same|second|third|fourth|fifth|first|highest|most|top|leads|lead|who leads|list them|all of them|complete list|those|these|he|she|they|him|her|his|their|it|that)\b", normalized)
        or re.search(r"\b(switch|change)\s+(?:the\s+)?(?:competition|tournament|league)\b", normalized)
    )
    if not is_fragment:
        return current

    # A fully recognized new RAG topic is not merged into an earlier SQL question.
    if current.route == "rag" and current.operation == "document_question":
        return current

    merged = current.to_dict()
    changed = False
    for key in ("route", "operation", "metric", "entity_type", "entity", "competition", "format", "season", "group_by"):
        weak_general = key == "route" and current.route == "general" and current.operation in {"general_question", "concept_question", "clarification"}
        weak_operation = key == "operation" and current.operation in {"general_question", "concept_question", "clarification"}
        if (merged.get(key) in (None, "") or weak_general or weak_operation) and previous.get(key) not in (None, ""):
            merged[key] = previous[key]
            changed = True

    # Rank/limit changes are first-class follow-up operations. A request such as
    # "Top 5 instead" changes the result window, not the underlying metric/entity.
    followup_operation_changed = False
    explicit_limit = _extract_limit(question)
    if explicit_limit is not None and previous.get("operation") == "rank_players":
        merged.update({
            "route": "sql",
            "operation": "rank_players",
            "metric": previous.get("metric"),
            "entity_type": None,
            "entity": None,
            "group_by": previous.get("group_by"),
            "rank": 1,
            "limit": explicit_limit,
            "sort_direction": previous.get("sort_direction", current.sort_direction),
        })
        changed = True
        followup_operation_changed = True
    elif _extract_rank(question) is None and current.limit == 1 and previous.get("limit"):
        merged["limit"] = previous.get("limit", 1)
        merged["rank"] = previous.get("rank", 1)
        changed = True
    elif _extract_rank(question) is not None:
        merged["rank"] = current.rank
        changed = True

    if not current.entity:
        previous_entity = _previous_result_entity(history)
        previous_entity = previous_entity or previous.get("entity")
        if previous_entity and re.search(r"\b(he|she|they|him|her|them|his|hers|their|it|that player|the player)\b", normalized):
            merged["entity_type"] = "player"
            merged["entity"] = previous_entity
            changed = True

    # A short follow-up can change the requested statistic. Preserve ranking-vs-
    # player semantics: "what about wickets?" after a leaderboard means a new
    # leaderboard, while "what about his wickets?" asks about the prior player.
    asks_runs_now = bool(re.search(r"\b(runs?|run|batting|scoring)\b", normalized))
    asks_wickets_now = bool(re.search(r"\b(wickets?|bowling)\b", normalized))
    asks_sr_now = bool(re.search(r"\b(strike rate|sr)\b", normalized))
    asks_economy_now = bool(re.search(r"\b(economy|economy rate)\b", normalized))
    asks_rank_now = _extract_rank(question)
    mentions_player_pronoun = bool(re.search(r"\b(he|she|they|him|her|his|hers|their|that player)\b", normalized))
    previous_operation = previous.get("operation")
    previous_is_ranking = previous_operation == "rank_players"
    previous_is_player_metric = previous_operation in {
        "player_runs", "player_wickets", "player_strike_rate", "player_economy_rate"
    }

    if previous_is_ranking and asks_rank_now and explicit_limit is None and not (asks_runs_now or asks_wickets_now or asks_sr_now or asks_economy_now):
        merged.update({
            "route": "sql", "operation": "rank_players", "metric": previous.get("metric"),
            "entity_type": None, "entity": None, "group_by": previous.get("group_by"),
            "rank": asks_rank_now, "limit": 1,
        })
        changed = True
        followup_operation_changed = True

    if (not followup_operation_changed) and (previous_is_ranking or previous_is_player_metric):
        explicit_metric_change = asks_sr_now or asks_economy_now or asks_wickets_now or asks_runs_now
        if explicit_metric_change:
            previous_entity = _previous_result_entity(history) or previous.get("entity")
            wants_player_metric = (not previous_is_ranking) or mentions_player_pronoun
            if wants_player_metric and not current.entity and previous_entity:
                if asks_sr_now:
                    merged.update({"route": "sql", "operation": "player_strike_rate", "metric": "strike_rate", "entity_type": "player", "entity": previous_entity, "group_by": None, "rank": 1, "limit": 1})
                    changed = True
                    followup_operation_changed = True
                elif asks_economy_now:
                    merged.update({"route": "sql", "operation": "player_economy_rate", "metric": "economy_rate", "entity_type": "player", "entity": previous_entity, "group_by": None, "rank": 1, "limit": 1})
                    changed = True
                    followup_operation_changed = True
                elif asks_wickets_now and not asks_runs_now:
                    merged.update({"route": "sql", "operation": "player_wickets", "metric": "bowler_wickets", "entity_type": "player", "entity": previous_entity, "group_by": None, "rank": 1, "limit": 1})
                    changed = True
                    followup_operation_changed = True
                elif asks_runs_now and not asks_wickets_now:
                    merged.update({"route": "sql", "operation": "player_runs", "metric": "batter_runs", "entity_type": "player", "entity": previous_entity, "group_by": None, "rank": 1, "limit": 1})
                    changed = True
                    followup_operation_changed = True
            elif previous_is_ranking and not wants_player_metric:
                if asks_sr_now:
                    metric, group, direction = "strike_rate", "batter", "desc"
                elif asks_economy_now:
                    metric, group, direction = "economy_rate", "bowler", "asc"
                elif asks_wickets_now and not asks_runs_now:
                    metric, group, direction = "bowler_wickets", "bowler", "desc"
                elif asks_runs_now and not asks_wickets_now:
                    metric, group, direction = "batter_runs", "batter", "desc"
                else:
                    metric = group = direction = None
                if metric:
                    merged.update({
                        "route": "sql", "operation": "rank_players", "metric": metric,
                        "entity_type": None, "entity": None, "group_by": group,
                        "rank": 1, "limit": max(1, min(int(previous.get("limit") or 1), 50)),
                        "sort_direction": direction,
                    })
                    changed = True
                    followup_operation_changed = True

    # A direct request to switch the competition changes only that filter and resets rank.
    if current.competition and re.search(r"\b(switch|change|instead|rather)\b", normalized) and re.search(r"\b(competition|tournament|league)\b", normalized):
        if previous.get("operation") in {"rank_players", "player_runs", "player_wickets", "player_matches", "player_teams", "team_count", "team_list", "team_wins"}:
            merged.update({
                "route": previous.get("route", "sql"),
                "operation": previous.get("operation"),
                "metric": previous.get("metric"),
                "entity_type": previous.get("entity_type"),
                "entity": previous.get("entity"),
                "group_by": previous.get("group_by"),
                "competition": current.competition,
                "rank": current.rank if _extract_rank(question) is not None else 1,
                "limit": previous.get("limit", 1),
            })
            changed = True
            followup_operation_changed = True

    if re.search(r"\b(who leads|who lead|who is leading|who tops|who is top)\b", normalized) and previous.get("operation") == "rank_players":
        merged.update({
            "route": "sql", "operation": "rank_players", "metric": previous.get("metric"),
            "entity_type": None, "entity": None, "group_by": previous.get("group_by"),
            "rank": 1, "limit": 1,
        })
        if current.competition:
            merged["competition"] = current.competition
        changed = True
        followup_operation_changed = True

    # Change an operation when the follow-up asks for a natural next view of the same entity.
    asks_player_team_followup = (
        re.search(r"\b(team|franchise)\b", normalized)
        or re.search(r"\b(where|which club)\b", normalized)
    ) and re.search(r"\b(play|belong|represent|from)\b", normalized)
    if asks_player_team_followup:
        entity = merged.get("entity") or _previous_result_entity(history)
        if entity:
            merged.update({"route": "sql", "operation": "player_teams", "metric": "team_appearances", "entity_type": "player", "entity": entity})
            changed = True
            followup_operation_changed = True
    elif re.search(r"\b(matches|games|appearances)\b", normalized) and re.search(r"\b(played|play|has|have|count|number|appeared)\b", normalized):
        entity = merged.get("entity") or _previous_result_entity(history)
        if entity:
            merged.update({"route": "sql", "operation": "player_matches", "metric": "matches_played", "entity_type": "player", "entity": entity})
            changed = True
            followup_operation_changed = True
    elif re.search(r"\b(list|show|all|names)\b", normalized) and previous.get("operation") in {"team_count", "team_list"}:
        merged.update({"route": "sql", "operation": "team_list", "metric": "team_names", "entity_type": None, "entity": None, "limit": 200})
        changed = True

    # If the user says "what about SA20?", preserve the metric while replacing the competition.
    if current.competition:
        merged["competition"] = current.competition
        changed = True
    if current.format:
        merged["format"] = current.format
        changed = True
    if current.season:
        merged["season"] = current.season
        changed = True
    metric_followup = bool(
        previous.get("operation") in {"rank_players", "player_runs", "player_wickets", "player_strike_rate", "player_economy_rate"}
        and (asks_runs_now or asks_wickets_now or asks_sr_now or asks_economy_now)
        and (_previous_result_entity(history) or previous.get("entity"))
    )
    if current.operation and current.operation not in {"general_question", "concept_question", "clarification"} and not metric_followup and not followup_operation_changed:
        merged["operation"] = current.operation
        merged["metric"] = current.metric or merged.get("metric")
        merged["route"] = current.route
        changed = True

    if not changed:
        return current

    merged["original_question"] = current.original_question
    merged["resolved_question"] = _render_resolved_question(merged, question)
    merged["context_used"] = True
    merged["parser"] = "context_merge"
    merged["confidence"] = max(float(current.confidence), 0.82)
    merged["filters"] = {
        "competition": merged.get("competition"),
        "format": merged.get("format"),
        "season": merged.get("season"),
    }
    # Context may satisfy a clarification raised by the fragment itself. Clear it
    # only when the merged operation now has the required metric/entity information.
    if merged.get("route") in {"sql", "rag"} and merged.get("operation") not in {None, "clarification"}:
        if merged.get("metric") or merged.get("operation") in {"team_list", "team_count", "match_count", "competition_list", "document_question"}:
            merged["clarification"] = None
    if merged.get("route") == "rag":
        expanded = expand_terminology(merged["resolved_question"])
        merged["retrieval_terms"] = expanded
        merged["retrieval_query"] = _build_rule_query(merged["resolved_question"], expanded)
    return QueryPlan.from_dict(merged)


def _render_resolved_question(plan: dict[str, Any], original: str) -> str:
    operation = plan.get("operation")
    entity = plan.get("entity")
    metric = plan.get("metric")
    competition = plan.get("competition")
    season = plan.get("season")
    fmt = plan.get("format")
    if operation == "rank_players":
        rank = int(plan.get("rank") or 1)
        rank_label = {1: "highest", 2: "second-highest", 3: "third-highest"}.get(rank, f"rank {rank}")
        metric_label = "runs" if metric == "batter_runs" else "wickets" if metric == "bowler_wickets" else str(metric)
        return f"Who is the {rank_label} by {metric_label}" + (f" in {competition}" if competition else "") + (f" for {season}" if season else "") + "?"
    if operation == "player_runs":
        return f"How many batting runs has {entity} scored" + (f" in {competition}" if competition else "") + "?"
    if operation == "player_wickets":
        return f"How many bowler-credited wickets has {entity} taken" + (f" in {competition}" if competition else "") + "?"
    if operation == "player_strike_rate":
        return f"What is the batting strike rate for {entity}" + (f" in {competition}" if competition else "") + "?"
    if operation == "player_economy_rate":
        return f"What is the bowling economy rate for {entity}" + (f" in {competition}" if competition else "") + "?"
    if operation == "player_matches":
        return f"How many distinct matches has {entity} appeared in" + (f" in {competition}" if competition else "") + "?"
    if operation == "player_teams":
        return f"Which teams has {entity} represented" + (f" in {competition}" if competition else "") + "?"
    if operation == "team_list":
        return "List all distinct team names" + (f" in {competition}" if competition else " in the selected dataset scope") + "."
    if operation == "competition_list":
        return "List the competitions represented in the imported match data with match counts."
    if operation == "document_question":
        return original
    pieces = [original]
    if competition and not re.search(rf"\b{re.escape(competition)}\b", original, re.I):
        pieces.append(f"Competition: {competition}.")
    if fmt and fmt not in original.upper():
        pieces.append(f"Format: {fmt}.")
    return " ".join(pieces)


def _llm_plan(question: str, history: list[dict[str, Any]] | None = None) -> QueryPlan | None:
    """Ask the local model for classification only; it must not answer the question."""
    from backend.services.llm import chat

    prior = [
        {"role": item.get("role"), "content": str(item.get("content", ""))[:300],
         "query_plan": item.get("query_plan")}
        for item in (history or [])[-6:]
    ]
    schema = {
        "route": "sql|rag|general|hybrid",
        "operation": "one of: player_runs, player_wickets, player_matches, player_teams, rank_players, team_count, team_list, competition_list, match_count, team_wins, player_strike_rate, document_question, general_question, custom_sql",
        "metric": "batter_runs|bowler_wickets|matches_played|strike_rate|economy_rate|wins|matches|team_names|other or null",
        "entity_type": "player|team|null",
        "entity": "literal entity name or null",
        "competition": "explicit competition or null",
        "format": "ODI|T20|TEST|null",
        "season": "explicit season or null",
        "rank": "integer, default 1",
        "limit": "integer, default 1",
        "sort_direction": "asc or desc; default desc, use asc for best/lowest economy rate",
        "group_by": "column concept or null",
        "clarification": "ask one necessary clarification or null",
        "confidence": "0..1"
    }
    prompt = f"""Classify and parse this cricket question. Do not answer it and do not generate SQL.
Use the conversation only to resolve omitted references. Explicit new entities, competitions,
formats and seasons override previous context. Do not copy stale filters when the user changes
competition. Prefer SQL for imported match/player statistics, RAG for laws/playing conditions,
and general for greetings or explanations not requiring uploaded documents.
Use the entity label as found in a scorecard if possible. Never invent an entity or statistic.
Return one JSON object matching this schema:
{json.dumps(schema, ensure_ascii=False)}
Recent context:
{json.dumps(prior, ensure_ascii=False, default=str)}
Question: {question}"""
    try:
        raw = chat(
            [{"role": "system", "content": "Return only valid JSON. You are a query parser, not an answer generator."},
             {"role": "user", "content": prompt}],
            json_mode=True,
            temperature=0.0,
            think=False,
        )
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        allowed_routes = {"sql", "rag", "general", "hybrid"}
        route = data.get("route") if data.get("route") in allowed_routes else "general"
        confidence = float(data.get("confidence", 0.5))
        plan = QueryPlan(
            original_question=question,
            resolved_question=question,
            route=route,
            operation=data.get("operation"),
            metric=data.get("metric"),
            entity_type=data.get("entity_type"),
            entity=data.get("entity"),
            competition=data.get("competition"),
            format=data.get("format"),
            season=data.get("season"),
            rank=max(1, min(int(data.get("rank", 1)), 100)),
            limit=max(1, min(int(data.get("limit", 1)), 50)),
            sort_direction="asc" if str(data.get("sort_direction", "desc")).lower() == "asc" else "desc",
            group_by=data.get("group_by"),
            clarification=data.get("clarification"),
            confidence=max(0.0, min(confidence, 1.0)),
            parser="llm_json",
        )
        return plan
    except Exception:
        logger.exception("QUERY_PLAN_LLM_FAILED")
        return None


def build_query_plan(
    question: str,
    history: list[dict[str, Any]] | None = None,
    *,
    has_documents: bool = True,
    has_tables: bool = True,
    use_llm_fallback: bool = True,
    available_competitions: list[str] | None = None,
    allow_dynamic_player_lookup: bool = True,
) -> QueryPlan:
    """Create one plan and merge context only for genuine elliptical follow-ups."""
    available = available_competitions if available_competitions is not None else _available_competitions()
    plan = parse_question(
        question,
        available_competitions=available,
        allow_dynamic_player_lookup=allow_dynamic_player_lookup,
    )
    plan = _merge_followup(plan, question, history)

    # Resolve unresolved aliases after context merging; canonical IDs always come from
    # the alias resource or the live imported player catalogue.
    if plan.entity_type == "player" and plan.entity:
        from backend.entities.resolver import resolve_player
        resolved = resolve_player(plan.entity)
        if resolved:
            plan.entity = resolved["canonical_name"]
            plan.filters["entity_resolution"] = resolved["matched_by"]

    if plan.route == "sql" and not has_tables:
        plan.route = "general"
        plan.clarification = "No structured cricket dataset is currently imported."
    elif plan.route == "rag" and not has_documents:
        plan.route = "general"
        plan.clarification = "No matching cricket reference documents are currently indexed."

    if plan.confidence < 0.60 and use_llm_fallback:
        inferred = _llm_plan(question, history)
        if inferred:
            # Deterministic explicit slots are retained; the model can classify only
            # the dimensions that could not be read reliably from the question.
            if plan.competition:
                inferred.competition = plan.competition
            if plan.format:
                inferred.format = plan.format
            if plan.season:
                inferred.season = plan.season
            if plan.entity:
                inferred.entity, inferred.entity_type = plan.entity, plan.entity_type
            if plan.metric:
                inferred.metric = plan.metric
            if plan.operation and plan.operation not in {"general_question"}:
                inferred.operation = plan.operation
            if inferred.route == "sql" and not has_tables:
                inferred.route = "general"
            if inferred.route == "rag" and not has_documents:
                inferred.route = "general"
            inferred.context_used = plan.context_used
            plan = inferred

    if plan.route == "rag" and not plan.retrieval_terms:
        expansions = expand_terminology(plan.resolved_question)
        plan.retrieval_terms = expansions
        plan.retrieval_query = _build_rule_query(plan.resolved_question, expansions)
    if plan.route == "sql":
        plan.filters.update({
            "competition": plan.competition,
            "format": plan.format,
            "season": plan.season,
        })
    logger.info(
        "QUERY_PLAN route=%s operation=%s metric=%s entity=%s competition=%s format=%s rank=%s limit=%s confidence=%.2f parser=%s",
        plan.route, plan.operation, plan.metric, plan.entity, plan.competition,
        plan.format, plan.rank, plan.limit, plan.confidence, plan.parser,
    )
    return plan
