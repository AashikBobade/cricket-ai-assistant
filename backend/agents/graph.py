"""Cricket AI routing, bounded Quick/Deep execution and evidence-grounded synthesis."""

import json
import logging
import re
import time
import uuid
from typing import Any

from backend import db
from backend.cricket_formats import (
    detect_requested_formats, is_standard_overs_question, standard_overs_answer,
)
from backend.config import settings
from backend.services import dataset_store, nl2sql
from backend.services.llm import chat
from backend.services.retrieval import hybrid_search
from backend.query.planner import build_query_plan
from backend.query.tool_planner import build_tool_plan
from backend.query.answer import format_sql_answer, format_player_identity_answer
from backend.rag_answer import render_deterministic_rag_answer, validate_rag_answer
from backend.observability import log_event, bind_log_context

logger = logging.getLogger("cricket.chat")

GENERAL_PATTERNS = (
    r"\bwhat can you do\b", r"\bwhat do you do\b", r"\bcapabilities\b",
    r"^hi\b", r"^hello\b", r"^hey\b", r"\bthank you\b", r"^thanks\b",
)

EXPLANATORY_RULE_PATTERNS = (
    r"\brules?\b", r"\blaws? of cricket\b", r"\bplaying conditions?\b",
    r"\bwhat happens when\b", r"\bwhat happens if\b", r"\bexplain\b",
    r"\bdifference between\b", r"\bdistinction between\b", r"\bdefine\b",
    r"\bmeaning of\b", r"\bhow is .* dismissed\b", r"\bwhat is (?:a|an|the) (?:no[- ]ball|wide|free hit|run[- ]out)",
)

CRICKET_RULE_TERMS = (
    "run-out", "run out", "no-ball", "no ball", "wide ball", "free hit", "lbw",
    "dismissal", "playing conditions", "laws of cricket",
)

DATA_PATTERNS = (
    r"\bhow many\b", r"\bmost runs\b", r"\btop \d+\b", r"\btop five\b",
    r"\bhighest\b", r"\blowest\b", r"\baverage\b", r"\bstrike rate\b",
    r"\beconomy rate\b", r"\b(who|which player)\b.*\b(scored|score)\b",
    r"\bwho won\b", r"\bwho took\b.*\bwickets?\b",
    r"\b(?:vs\.?|versus|against)\b.*\b(match|game|fixture|winner|won|result)\b",
    r"\b(match|game|fixture|winner|won|result)\b.*\b(?:vs\.?|versus|against)\b",
    r"\b(which|what) team\b.*\b(won|wins)\b", r"\bteam wins?\b",
    r"\bwon the most\b", r"\b(most|highest|top)\b.*\bwickets?\b",
    r"\bmatches?\b.*\b(count|many|played|won)\b",
    r"\b(tournaments?|competitions?)\b",
    r"\bwhich all (?:tournaments?|competitions?)\b",
    r"\bstatistics\b", r"\bstats\b",
    r"\bcompare\b", r"\bpercentage\b", r"\bseason\b.*\b(run|win|wicket)",
    r"\bmost run[- ]outs?\b", r"\bmost no[- ]balls?\b", r"\bmost wides?\b",
    r"\b(run[- ]outs?|no[- ]balls?|wides?)\b.*\b(count|many|most|frequency)\b",
    r"\b(how many|count|number of|total)\b.*\b(teams?|franchises?)\b",
    r"\b(list|show|name|names|give me|tell me)\b.*\b(teams?|franchises?)\b",
    r"\b(all|every)\b.*\b(teams?|franchises?)\b",
    r"\b(what are|which are|who are)\b.*\b(teams?|franchises?)\b",
    r"\bwhich teams?\b.*\b(in|from|play|compete)\b",
    r"\b(which|what) teams?\b.*\b(play(?:s|ed)? for|belong(?:s|ed)?(?: to)?|represent(?:s|ed)?)\b",
    r"\bwho\b.*\b(play(?:s|ed)? for|belong(?:s|ed)?(?: to)?)\b",
)

HYBRID_PATTERNS = (
    r"\bcompare\b.*\b(document|rulebook|playing conditions|laws)\b",
    r"\baccording to\b.*\b(data|statistics)\b.*\b(document|rules|law)\b",
    r"\bcombine\b.*\b(statistics|data)\b.*\b(document|rules|law)\b",
    r"\bhow do the rules affect\b.*\b(statistics|data|results)\b",
)

FORMAT_COMPARISON_PATTERNS = (
    r"\bdifferent\b", r"\bdifferenc(?:e|es)\b", r"\bcompare\b",
    r"\bchanges?\b", r"\bversus\b", r"\bvs\.?\b",
    r"\bwhat differs\b", r"\bwhich rules differ\b",
)



def _matches(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def choose_route(
    question: str,
    has_tables: bool,
    has_documents: bool,
    history: list[dict[str, Any]] | None = None,
) -> str:
    text = question.strip().lower()
    if _matches(GENERAL_PATTERNS, text):
        return "general"

    # Standard scheduled overs per side are format rules, not delivery-table
    # aggregates. Avoid the malformed JOIN/AVG SQL seen in the V1.2.3 logs.
    if is_standard_overs_question(question):
        return "general"

    requested_formats = detect_requested_formats(question)
    if (
        len(requested_formats) >= 2
        and _matches(FORMAT_COMPARISON_PATTERNS, text)
        and (
            "rule" in text or "condition" in text or "law" in text
            or "different" in text or "difference" in text
        )
    ):
        return "rag" if has_documents else "general"

    data_intent = _matches(DATA_PATTERNS, text)
    explanatory_rule = _matches(EXPLANATORY_RULE_PATTERNS, text)
    mentions_rule_topic = any(term in text for term in CRICKET_RULE_TERMS)

    if _matches(HYBRID_PATTERNS, text) and has_tables and has_documents:
        return "hybrid"

    # A clearly explanatory rules question should never be sent to SQL merely because
    # it mentions a batter, bowler, dismissal, run-out, no-ball or wide.
    if explanatory_rule:
        return "rag" if has_documents else "general"

    # Statistical questions about run-outs/no-balls/wides belong to SQL.
    if data_intent:
        return "sql" if has_tables else ("rag" if has_documents and mentions_rule_topic else "general")

    if mentions_rule_topic and has_documents:
        return "rag"
    if has_documents and not has_tables:
        return "rag"
    return "general"


def _last_user_question(history: list[dict[str, Any]]) -> str | None:
    for item in reversed(history):
        if item.get("role") == "user":
            content = str(item.get("content", "")).strip()
            if content:
                return content
    return None


def _latest_sql_context(
    history: list[dict[str, Any]] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Return the question and result belonging to the most recent SQL answer."""
    items = history or []
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if item.get("role") != "assistant" or not item.get("sql") or not item.get("rows"):
            continue
        preceding_question = next(
            (
                str(candidate.get("content", "")).strip()
                for candidate in reversed(items[:index])
                if candidate.get("role") == "user" and str(candidate.get("content", "")).strip()
            ),
            None,
        )
        return preceding_question, item
    return None, None


def _resolve_player_metric_followup(
    question: str,
    history: list[dict[str, Any]],
    available_competitions: list[str],
) -> dict[str, Any] | None:
    """Resolve an explicit player-stat anaphor from the immediately prior SQL result."""
    if not history or history[-1].get("role") != "assistant":
        return None
    if not re.search(r"\b(he|she|they|him|her|his|their|that player|the same player)\b", question, re.I):
        return None
    if not re.search(
        r"\b(runs?|scor(?:e|ed|ing)|wickets?|strike rate|economy(?: rate)?|matches|games|average|overs|boundaries)\b",
        question,
        re.I,
    ):
        return None

    previous = history[-1]
    if not previous.get("sql") or not previous.get("rows"):
        return None
    plan = previous.get("query_plan") or {}
    if plan.get("entity_type") != "player":
        return None
    entity = str(plan.get("entity") or "").strip()
    if not entity:
        return None

    resolved = re.sub(r"\b(?:his|her|their)\b", f"{entity}'s", question, flags=re.I)
    resolved = re.sub(r"\b(?:he|she|they|him|them|that player|the same player)\b", entity, resolved, flags=re.I)
    resolved = resolved.strip()
    inherited_competition = None
    previous_competition = plan.get("competition")
    if previous_competition:
        from backend.entities.resolver import resolve_competition
        if not resolve_competition(question, available_competitions) and not re.search(
            r"\b(all (?:imported )?(?:data|competitions|datasets)|across all (?:data|competitions|datasets)|overall)\b",
            question,
            re.I,
        ):
            inherited_competition = str(previous_competition)
            resolved = resolved.rstrip(" ?.!\t") + f" in {inherited_competition}?"

    filters = plan.get("filters") or {}
    return {
        "resolved_question": resolved,
        "inherited_competition": inherited_competition,
        "player_hint": {
            "canonical_name": entity,
            "person_id": filters.get("player_person_id"),
            "scorecard_labels": filters.get("scorecard_labels") or [entity],
            "matched_text": entity,
            "matched_by": "recent_sql_result",
            "confidence": 1.0,
            "provenance": filters.get("identity_provenance"),
        },
    }


def _history_text(history: list[dict[str, Any]] | None) -> str:
    """Build bounded conversational context, including prior tool evidence when available."""
    messages = (history or [])[-settings.max_history_messages:]
    parts: list[str] = []
    for item in messages:
        block = f"{item.get('role', 'user').upper()}: {str(item.get('content', ''))[:600]}"
        if item.get("sql"):
            block += f"\nPrevious executed SQL: {str(item['sql'])[:500]}"
        rows = item.get("rows") or []
        if rows:
            block += "\nPrevious SQL result sample: " + json.dumps(
                rows[:5], ensure_ascii=False, default=str
            )[:700]
        sources = item.get("sources") or []
        if sources:
            source_labels = [
                {
                    "filename": source.get("filename"),
                    "page": source.get("page_number"),
                    "section": source.get("section"),
                }
                for source in sources[:4]
            ]
            block += "\nPreviously cited document sources: " + json.dumps(
                source_labels, ensure_ascii=False, default=str
            )[:400]
        parts.append(block)
    text = "\n".join(parts)
    return text[-settings.max_history_chars:]


def resolve_followup_question(question: str, history: list[dict[str, Any]]) -> str:
    """Resolve obvious dataset references and short anaphoric follow-ups."""
    text = question.strip()
    lowered = text.lower()
    previous = _last_user_question(history)
    prior_sql_question, prior_sql_message = _latest_sql_context(history)

    # "List them all" after a team-count answer should be an exact dataset query,
    # not a generic assistant response or another LLM rewrite.
    is_list_request = bool(
        re.search(r"\b(list|show|name|names|give|tell)\b", lowered)
    )
    if (
        is_list_request
        and prior_sql_question
        and re.search(r"\b(how many|count|number of)\b.*\bteams?\b", prior_sql_question.lower())
        and re.search(r"\b(them|those|these|all)\b", lowered)
    ):
        from backend.entities.resolver import (
            competition_alias_index, normalize_key, resolve_competition,
        )
        registry = [
            str(value)
            for dataset in db.list_datasets()
            for value in dataset.get("competitions", [])
        ]
        competition = resolve_competition(prior_sql_question, registry)
        alias_hint = None
        if competition:
            normalized_prior = f" {normalize_key(prior_sql_question)} "
            for alias, targets in competition_alias_index(registry).items():
                if competition not in targets or alias == normalize_key(competition):
                    continue
                if f" {alias} " not in normalized_prior:
                    continue
                pattern = r"(?<![a-z0-9])" + r"[\s_-]+".join(
                    re.escape(part) for part in alias.split()
                ) + r"(?![a-z0-9])"
                match = re.search(pattern, prior_sql_question, re.I)
                if match:
                    alias_hint = match.group(0)
                    if len(alias.replace(" ", "")) <= 5:
                        alias_hint = alias_hint.upper()
                    break
        if competition:
            scope_hint = f" in {alias_hint} ({competition})" if alias_hint else f" in {competition}"
        else:
            scope_hint = " in the selected dataset scope"
        rewritten = (
            "List all distinct team names appearing as either team1 or team2"
            f"{scope_hint} in the imported match data."
        )
        logger.info("FOLLOWUP_RESOLVED original=%r rewritten=%r", text, rewritten)
        return rewritten

    # Resolve player pronouns from the previous SQL row, e.g. "who scored most?"
    # followed by "which team does he play for?". The player name is grounded in
    # the actual query result rather than guessed from a language-model rewrite.
    pronoun_team_question = bool(
        re.search(r"\b(which|what) teams?\b", lowered)
        and re.search(r"\b(he|she|they|him|her|them|the player)\b", lowered)
        and re.search(r"\b(play|belong|represent)\b", lowered)
    )
    if pronoun_team_question and prior_sql_message:
        prior_rows = prior_sql_message.get("rows") or []
        player_name = next(
            (str(row.get("batter")).strip() for row in prior_rows if row.get("batter")),
            None,
        )
        if player_name:
            rewritten = f"Which team did {player_name} represent?"
            logger.info("FOLLOWUP_RESOLVED original=%r rewritten=%r", text, rewritten)
            return rewritten

    # Resolve the common format-comparison follow-up without another LLM call.
    # The active subject is the prior substantive question, not the words "it" or "same".
    target_formats = detect_requested_formats(text)
    same_as_format = bool(
        re.search(
            r"\b(?:same as|the same|is it same|is that same|are they the same|does it match)\b",
            lowered,
        )
    )
    if same_as_format and target_formats and history:
        prior_question = next(
            (
                str(item.get("content", "")).strip()
                for item in reversed(history)
                if item.get("role") == "user"
                and len(str(item.get("content", "")).split()) >= 5
            ),
            previous,
        )
        prior_formats = detect_requested_formats(prior_question or "")
        if prior_question and prior_formats:
            target = target_formats[-1]
            if target not in prior_formats:
                rewritten = (
                    f"Compare the rule or playing-condition topic in this earlier question "
                    f"with {target} cricket: {prior_question}. Are the relevant provisions "
                    "the same or different?"
                )
                logger.info("FOLLOWUP_RESOLVED original=%r rewritten=%r", text, rewritten)
                return rewritten

    # Resolve plural references to a preceding SQL result, e.g. "which tournaments
    # do they belong to?" after a total-match count. This must become a data query.
    asks_tournaments = bool(re.search(r"\b(tournaments?|competitions?)\b", lowered))
    refers_back = bool(re.search(r"\b(they|them|those|these|those matches|the matches)\b", lowered))
    has_prior_sql_result = any(
        item.get("role") == "assistant" and item.get("sql") and item.get("rows")
        for item in history
    )
    if asks_tournaments and (refers_back or has_prior_sql_result) and has_prior_sql_result:
        rewritten = (
            "List the tournaments or competitions represented by the matches in the previous "
            "SQL result, with the match count for each competition."
        )
        logger.info("FOLLOWUP_RESOLVED original=%r rewritten=%r", text, rewritten)
        return rewritten

    if re.fullmatch(r"(?:what about|and|how about)\s+(?:the\s+)?previous dataset\??", lowered):
        if previous:
            return f"{previous} (for the previous imported dataset)"
        return "How many matches are in the previous imported dataset?"

    if re.fullmatch(r"(?:what about|and|how about)\s+(?:the\s+)?latest dataset\??", lowered):
        if previous:
            return f"{previous} (for the latest imported dataset)"

    if not history:
        return text

    # Only spend an additional model call on genuinely elliptical follow-ups.
    followup_fragment = (
        len(text.split()) <= 6
        and (
            re.match(r"^(and|what about|how about|same for|instead|also|is it|is that|it's|its)\b", lowered)
            or re.search(r"\b(he|she|him|her|they|them|it|that|those|these|there|second|first)\b", lowered)
        )
    )
    if not followup_fragment:
        return text

    context = _history_text(history)
    try:
        rewritten = chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the latest user follow-up as one self-contained cricket question. "
                        "Use conversation history only to resolve references. Do not answer it. "
                        "Do not add facts, seasons, competitions or metrics that were not stated. "
                        "Return only the rewritten question."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Conversation:\n{context}\n\nLatest follow-up:\n{text}",
                },
            ],
            temperature=0.0,
            think=False,
        ).strip().strip('"')
        if rewritten and len(rewritten) <= 500:
            logger.info("FOLLOWUP_RESOLVED original=%r rewritten=%r", text, rewritten)
            return rewritten
    except Exception:
        logger.exception("FOLLOWUP_RESOLUTION_FAILED question=%r", text)
    return text


def _scope_for_competition(question: str, selected_scope: str) -> str:
    """Validate named competitions without silently narrowing an All-data query.

    If the user selected All, keep All and let NL2SQL filter by the real competition
    value. If the user explicitly selected one dataset, ensure the named competition
    exists within that selection.
    """
    from backend.entities.resolver import resolve_competition

    available = [
        str(competition)
        for dataset in db.list_datasets()
        if selected_scope == "all" or dataset.get("dataset_id") == selected_scope
        for competition in dataset.get("competitions", [])
    ]
    requested = resolve_competition(question, available)
    if not requested:
        return selected_scope
    if any(requested.casefold() == value.casefold() for value in available):
        return selected_scope
    return f"__competition_not_found__:{requested}"


def _retrieve(
    question: str,
    mode: str,
    request_id: str,
    dataset_scope: str,
) -> list[dict[str, Any]]:
    requested_formats = detect_requested_formats(question)
    formats_to_search = requested_formats if len(requested_formats) >= 2 else [
        requested_formats[0] if requested_formats else None
    ]
    all_sources: list[dict[str, Any]] = []
    # Do not shrink comparison retrieval below the configured top-k. The old
    # Quick-mode cap of five excluded exact clauses (notably clause 13.9) even
    # though the saved retrieval benchmark found them at ranks six through eight.
    per_format_cap = 8 if mode == "quick" else 10
    per_format_limit = min(settings.retrieval_top_k, per_format_cap)

    for format_scope in formats_to_search:
        if format_scope:
            comparison_hint = ""
            if len(requested_formats) >= 2:
                lowered_question = question.lower().replace("-", " ")
                if "no ball" in lowered_question or "wide" in lowered_question or "free hit" in lowered_question:
                    comparison_hint = (
                        " Compare only the requested delivery-rule provisions: criteria for calling "
                        "a No ball or Wide, penalty and scoring, whether it counts as a valid ball, "
                        "which call overrides the other, dismissal restrictions, and free-hit consequences."
                    )
                else:
                    comparison_hint = (
                        " Compare relevant provisions covering scheduled innings length and overs, "
                        "bowler quota, powerplays, fielding restrictions, DRS/reviews, drinks or "
                        "intervals, ball requirements, and any other explicitly different provisions."
                    )
            scoped_question = (
                f"{question}\nRetrieve evidence specifically from {format_scope} "
                "playing conditions. Prefer clauses governing this exact format."
                + comparison_hint
            )
        else:
            scoped_question = question
        hits = hybrid_search(
            "cricket",
            scoped_question,
            top_k=per_format_limit,
            request_id=request_id,
            dataset_scope=dataset_scope,
            format_scope=format_scope,
        )
        asks_bowler_quota = bool(
            re.search(r"\b(bowler|per bowler)\b", question, re.I)
            and re.search(r"\bovers?\b", question, re.I)
        )
        should_target_bowler_clause = (
            len(requested_formats) >= 2
            or (len(requested_formats) == 1 and asks_bowler_quota)
        ) and not any(term in question.lower() for term in ("wide", "no ball", "no-ball", "free hit"))
        if should_target_bowler_clause:
            # Comparisons need independently retrieved evidence for the same
            # dimension on both sides. Ask for the canonical clause directly;
            # the clause number/topic is generic, not a tournament-specific rule.
            targeted = hybrid_search(
                "cricket",
                "13.9 Number of overs per bowler. Maximum overs per bowler in an innings. "
                "No bowler shall bowl more than a specified number of overs in an innings.",
                top_k=4,
                request_id=request_id,
                dataset_scope=dataset_scope,
                format_scope=format_scope,
            )
            existing_keys = {
                (str(item.get("document_id")), str(item.get("page_number")), str(item.get("section")))
                for item in hits
            }
            for item in targeted:
                key = (str(item.get("document_id")), str(item.get("page_number")), str(item.get("section")))
                if key not in existing_keys:
                    hits.append(item)
                    existing_keys.add(key)
        logger.info(
            "RAG_FORMAT_RETRIEVAL request_id=%s requested_format=%s dataset_scope=%s hits=%s",
            request_id, format_scope or "ALL_FORMATS", dataset_scope, len(hits),
        )
        for hit in hits:
            all_sources.append(
                {
                    "filename": hit.get("filename"),
                    "page_number": hit.get("page_number"),
                    "section": hit.get("section"),
                    "content": hit.get("content", ""),
                    "document_id": hit.get("document_id"),
                    "score": hit.get("fusion_score"),
                    "format_scope": hit.get("format_scope", "ALL_FORMATS"),
                    "requested_format": format_scope or "ALL_FORMATS",
                }
            )

    # Deduplicate chunks if global documents are eligible in both sides of a comparison.
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for source in all_sources:
        key = (
            str(source.get("document_id")),
            str(source.get("section")) + "|" + str(source.get("page_number")),
            str(source.get("requested_format")),
        )
        existing = unique.get(key)
        if existing is None or float(source.get("score") or 0) > float(existing.get("score") or 0):
            unique[key] = source
    return list(unique.values())


def _general_answer(
    question: str,
    history: list[dict[str, Any]] | None = None,
    mode: str = "quick",
    plan: dict[str, Any] | None = None,
) -> str:
    """Answer general questions without fabricating dataset or document evidence.

    Static format allocations are answered deterministically; other general questions
    are delegated to the local model with bounded application context.
    """
    overs_answer = standard_overs_answer(question)
    if overs_answer:
        return overs_answer

    context = _history_text(history) or "(none)"
    from backend.entities.resolver import load_aliases
    alias_resource = load_aliases()
    terminology_reference = {
        "scorecard_abbreviations": alias_resource.get("scorecard_abbreviations", {}),
        "terminology_aliases": alias_resource.get("terms", {}),
        "concept_glossary": alias_resource.get("concept_glossary", {}),
    }
    capabilities = {
        "structured_data": "Imported Cricsheet match and delivery records in DuckDB; answers are computed from imported data.",
        "reference_documents": "Uploaded and indexed cricket documents; rules and playing-condition answers require retrieved evidence.",
        "terminology": "Common cricket terms and scorecard abbreviations can be explained; source-specific rules must be cited when available.",
        "limits": "No live scores or external real-time data are connected. Player statistics and affiliations are limited to imported records.",
    }
    prompt = f"""Answer the latest user question conversationally and accurately.
Use the conversation only to resolve references. Do not pretend to have queried a dataset
or read a document when the plan says otherwise. Do not claim live/current statistics.
When asked about this application's capabilities, describe the capability metadata below
in your own words rather than using a canned response. If a question requires a statistic
that has not been queried, explain that the imported data must be queried rather than guessing.

CAPABILITY METADATA:
{json.dumps(capabilities, ensure_ascii=False)}

CRICKET TERMINOLOGY REFERENCE (glossary and entity/term definitions only; not statistics):
{json.dumps(terminology_reference, ensure_ascii=False)}
When the question is about a scorecard abbreviation or glossary term, use the reference above and
explain context-dependent meanings (for example, the same abbreviation can mean
something different in batting, bowling or extras columns). Do not turn aliases into
claims about a player's statistics or team affiliation.

QUERY PLAN:
{json.dumps(plan or {}, ensure_ascii=False, default=str)}

CONVERSATION:
{context}

QUESTION:
{question}

Answer directly. Use at most 130 words."""
    try:
        return chat(
            [
                {"role": "system", "content": "You are Cricket AI. Be helpful, precise and honest about data access."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            think=(mode == "deep" and settings.llm_think_deep),
        )
    except Exception as exc:
        logger.exception("GENERAL_ANSWER_FAILED")
        return f"I couldn't complete this general response because the local language model is unavailable: {exc}"


def _format_simple_sql_answer(
    question: str, sql_result: dict[str, Any],
) -> str | None:
    """Format common SQL results directly to avoid needless LLM latency or drift."""
    rows = sql_result.get("rows") or []
    if not rows:
        return None
    scope = str(sql_result.get("dataset_scope") or "all")
    scope_text = "across all imported dataset versions" if scope == "all" else "in the selected dataset version"
    first = rows[0]

    if "total_matches" in first:
        count = int(first["total_matches"] or 0)
        return f"There are **{count:,} matches** {scope_text}."

    if "team_count" in first:
        count = int(first["team_count"] or 0)
        return (
            f"There are **{count:,} distinct teams** {scope_text}. "
            "The count follows the team-name normalization applied for the selected competition."
        )

    if all("team" in row and set(row).issubset({"team"}) for row in rows):
        teams = [str(row["team"]) for row in rows if row.get("team")]
        if teams:
            listing = "\n".join(f"{index}. {team}" for index, team in enumerate(teams, start=1))
            return (
                f"Found **{len(teams)} teams ({len(teams)} distinct team names)** {scope_text}:\n\n{listing}"
            )

    if all({"team", "matches_played", "last_seen"}.issubset(row) for row in rows):
        details = []
        for row in rows:
            last_seen = str(row.get("last_seen") or "date unavailable")[:10]
            details.append(
                f"- **{row['team']}** — {int(row.get('matches_played') or 0):,} matches; "
                f"last recorded {last_seen}"
            )
        lead = (
            f"Based on batting and bowling appearances in the imported match data, "
            f"**{rows[0]['team']}** is the most recently recorded team for this player "
            f"({str(rows[0].get('last_seen') or 'date unavailable')[:10]})."
        )
        return lead + "\n\nOther recorded team appearances:\n" + "\n".join(details)

    if all({"competition", "match_count"}.issubset(row) for row in rows):
        details = "\n".join(
            f"- **{row['competition']}** — {int(row['match_count'] or 0):,} matches"
            for row in rows
        )
        return f"The imported matches are from these competitions:\n\n{details}"

    if "team" in first and "wins" in first:
        return (
            f"**{first['team']}** has the most wins {scope_text}, with "
            f"**{int(first['wins'] or 0):,} wins**."
        )

    if "batter" in first and "player_runs" in first:
        return (
            f"**{first['batter']}** is the top run-scorer {scope_text}, with "
            f"**{int(first['player_runs'] or 0):,} batter runs**."
        )

    if "bowler" in first and "wickets" in first:
        return (
            f"**{first['bowler']}** has the most bowler-credited wickets {scope_text}: "
            f"**{int(first['wickets'] or 0):,} wickets**."
        )

    return None


def _synthesise(
    question: str,
    history: list[dict[str, Any]],
    route: str,
    sql_result: dict[str, Any] | None,
    sources: list[dict[str, Any]],
    mode: str,
) -> str:
    requested_formats = detect_requested_formats(question)
    format_source_counts = {
        fmt: sum(1 for source in sources if source.get("requested_format") == fmt)
        for fmt in requested_formats
    }
    # Send concise excerpts to the local model while preserving full source payloads
    # for the UI. This prevents long document chunks from consuming the context window.
    synthesis_sources = [
        {
            "filename": source.get("filename"),
            "page_number": source.get("page_number"),
            "section": source.get("section"),
            "format_scope": source.get("format_scope"),
            "requested_format": source.get("requested_format"),
            "score": source.get("score"),
            "content": str(source.get("content", ""))[:700],
        }
        for source in sources
    ]
    evidence = {
        "executed_sql": (sql_result or {}).get("sql"),
        "sql_result_rows": (sql_result or {}).get("rows", [])[:20],
        "executed_queries": [
            {
                "name": item.get("name"),
                "purpose": item.get("purpose"),
                "sql": item.get("sql"),
                "rows": (item.get("rows") or [])[:20],
            }
            for item in (sql_result or {}).get("query_results", [])[:4]
        ],
        "bundle_mode": (sql_result or {}).get("bundle_mode"),
        "dataset_scope": (sql_result or {}).get("dataset_scope"),
        "requested_formats": requested_formats,
        "format_source_counts": format_source_counts,
        "document_sources": synthesis_sources,
    }
    evidence_text = json.dumps(evidence, ensure_ascii=False, default=str)
    prompt = f"""You are Cricket AI, an evidence-grounded cricket analyst.
Answer only the latest question. Use conversation history only to resolve references.
SQL rows are authoritative for dataset calculations. You may calculate differences,
percentages and rates from returned values; show the formula and never invent inputs.
If SQL returned a strike_rate field, report that value directly as runs per 100 balls;
do not divide it by 100 again. Typical cricket strike rates are expressed around 100+, not 1.3.
An empty SQL result means no matching records were found for the selected dataset scope.
A competition match count is not a team's win count. Team wins require grouping by winner.

For document/rules answers:
- Use only the supplied retrieved excerpts for factual claims; do not use general cricket knowledge.
- If the excerpts do not establish a requested detail, say so rather than infer it.
- Never describe a No ball as a valid ball; only valid balls count among the six balls of an over when the evidence establishes that rule.
- Cite each material claim as [filename, page N, section]. Never invent pages or citations.
- Keep format-specific evidence separate. Do not substitute evidence from a different format.

When executed_queries contains more than one entry, each entry is an independently validated
query result. If bundle_mode is "keyed", queries share dataset_id and match_id and may be
combined only within matching keys. If bundle_mode is "independent", present each result
separately under its purpose; do not imply a relationship between rows from different queries.

MODE: {mode}
ROUTE: {route}
CONVERSATION HISTORY:
{_history_text(history) or '(none)'}

LATEST QUESTION:
{question}

EVIDENCE JSON:
{evidence_text}

Give a direct answer in at most 150 words. Use short headings or bullets only when helpful.
Do not repeat the question. Do not pad with generic caveats. State dataset scope when using SQL
and identify only material uncertainty or missing evidence."""

    return chat(
        [
            {
                "role": "system",
                "content": "You are Cricket AI. Never fabricate cricket rules, SQL results, or citations.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        think=(mode == "deep" and settings.llm_think_deep),
    )


def _validate_plan_competition(plan: dict[str, Any], selected_scope: str) -> tuple[str | None, list[str]]:
    """Resolve an explicit competition against the imported registry and selected scope."""
    requested = plan.get("competition")
    if not requested:
        return None, []
    from backend.entities.resolver import normalize_key

    available = [
        str(competition)
        for item in db.list_datasets()
        if selected_scope == "all" or item.get("dataset_id") == selected_scope
        for competition in item.get("competitions", [])
    ]
    for actual in available:
        if normalize_key(actual) == normalize_key(str(requested)):
            plan["competition"] = actual
            return None, sorted(set(available))
    return str(requested), sorted(set(available))


def _format_dataset_inventory() -> str:
    """Describe only datasets/documents actually present in the local registry."""
    datasets = db.list_datasets()
    documents = [
        item for item in db.list_documents("cricket")
        if item.get("status") == "ready" and item.get("kind") == "document"
    ]
    if not datasets and not documents:
        return (
            "No cricket datasets or reference documents are currently registered. "
            "Import a Cricsheet ZIP to enable match statistics, or upload a rulebook/PDF "
            "to enable document-grounded answers."
        )

    lines: list[str] = []
    if datasets:
        lines.append(f"**Imported match datasets ({len(datasets)} snapshot(s)):**")
        all_competitions: set[str] = set()
        for item in datasets:
            competitions = sorted({str(value).strip() for value in item.get("competitions", []) if str(value).strip()})
            all_competitions.update(competitions)
            counts = []
            if item.get("matches_count") is not None:
                counts.append(f"{int(item.get('matches_count') or 0):,} matches")
            if item.get("deliveries_count") is not None:
                counts.append(f"{int(item.get('deliveries_count') or 0):,} deliveries")
            detail = ", ".join(counts) if counts else "record counts unavailable"
            competition_text = "; competitions: " + ", ".join(competitions) if competitions else ""
            lines.append(f"- **{item.get('dataset_name') or 'Imported dataset'}** — {detail}{competition_text}")
        if all_competitions:
            lines.append("\n**Competition names present in imported records:** " + ", ".join(sorted(all_competitions)))
    if documents:
        lines.append(f"\n**Indexed reference documents ({len(documents)}):**")
        for item in documents:
            scope = item.get("format_scope") or "ALL_FORMATS"
            lines.append(f"- **{item.get('filename') or 'Untitled document'}** — {scope}")
    lines.append("\nThe available competition inventory is read from the imported dataset registry; new imports appear here automatically.")
    return "\n".join(lines)


def _format_capability_answer() -> str:
    datasets = db.list_datasets()
    documents = [
        item for item in db.list_documents("cricket")
        if item.get("status") == "ready" and item.get("kind") == "document"
    ]
    competitions = sorted({
        str(value).strip()
        for dataset in datasets
        for value in dataset.get("competitions", [])
        if str(value).strip()
    })
    lines = ["This workspace can answer only from its currently available evidence:"]
    if datasets:
        lines.append(
            f"- Match-data analysis is available across {len(datasets)} imported dataset "
            f"snapshot(s), including SQL-backed counts, rankings and player/team statistics."
        )
        lines.append("- Imported competitions: " + ", ".join(competitions or ["none recorded"]) + ".")
    else:
        lines.append("- No match-data snapshot is currently available for statistical questions.")
    if documents:
        formats = sorted({str(item.get("format_scope") or "ALL_FORMATS") for item in documents})
        lines.append(
            f"- Document-grounded rule answers are available from {len(documents)} indexed document(s) "
            f"covering: {', '.join(formats)}."
        )
    else:
        lines.append("- No indexed rulebook or reference document is currently available.")
    lines.append("I do not use live scores, web results or unstored cricket facts; unsupported requests are identified instead of guessed.")
    return "\n".join(lines)


def _format_runtime_overview() -> str:
    """A short greeting based on the evidence currently available to the session."""
    datasets = db.list_datasets()
    documents = [
        item for item in db.list_documents("cricket")
        if item.get("status") == "ready" and item.get("kind") == "document"
    ]
    parts: list[str] = []
    if datasets:
        parts.append(f"{len(datasets)} imported match-data snapshot(s)")
    if documents:
        parts.append(f"{len(documents)} indexed reference document(s)")
    evidence = " and ".join(parts) if parts else "no imported data or indexed documents"
    return f"Hello. This workspace currently has {evidence}. Ask a question about the available evidence to begin."


def _format_competition_distinction(plan: dict[str, Any]) -> str:
    competitions = [str(value) for value in (plan.get("filters") or {}).get("competitions", [])]
    if len(competitions) < 2:
        return "I can only confirm competition distinctions for names present in the imported dataset registry."
    joined = " and ".join(f"**{name}**" for name in competitions)
    return (
        f"Correct — {joined} are separate competitions in your imported match catalogue. "
        "I should keep their match statistics, team inventories and filters separate when answering."
    )


def _run_planner_query_bundle(
    plan: dict[str, Any],
    question: str,
    history: list[dict[str, Any]],
    dataset_scope: str,
    request_id: str,
) -> dict[str, Any]:
    """Run independent planner queries and combine records by stable match keys."""
    queries = plan.get("planner_queries") or []
    if not isinstance(queries, list) or not 1 <= len(queries) <= 4:
        raise ValueError("The planner query bundle must contain between one and four queries.")

    # Only queries that explicitly project both keys are validated at match
    # grain. Global leaderboards and career totals are valid independent
    # results and must not be rewritten into per-match aggregates.
    query_key_flags = [
        nl2sql.sql_projects_match_keys(str(item.get("sql") or ""))
        if isinstance(item, dict) else False
        for item in queries
    ]
    all_keyed = all(query_key_flags)
    keyed: dict[tuple[str, str], dict[str, Any]] = {}
    query_results: list[dict[str, Any]] = []
    total_seconds = 0.0
    names: set[str] = set()
    for index, item in enumerate(queries, start=1):
        if not isinstance(item, dict):
            raise ValueError("A planner query bundle item is malformed.")
        name = str(item.get("name") or f"query_{index}").strip()[:50]
        purpose = str(item.get("purpose") or "").strip()
        sql = str(item.get("sql") or "").strip()
        if not purpose or not sql or name.casefold() in names:
            raise ValueError("Each bundled query needs a unique name, purpose, and SELECT statement.")
        names.add(name.casefold())

        single_plan = dict(plan)
        single_plan.update({
            "original_question": purpose,
            "resolved_question": purpose,
            "operation": "tool_sql",
            "metric": None,
            "planner_sql": sql,
            "planner_queries": [],
            "requires_match_keys": query_key_flags[index - 1],
        })
        if "from matches" in sql.casefold():
            single_plan["entity_type"] = None
            single_plan["entity"] = None
        result = nl2sql.run_nl2sql(
            purpose,
            history=history,
            dataset_scope=dataset_scope,
            request_id=f"{request_id}:{name}",
            query_plan=single_plan,
            sql_override=sql,
        )
        rows = result.get("rows") or []
        total_seconds += float(result.get("execution_seconds") or 0)
        query_results.append({
            "name": name,
            "purpose": purpose,
            "sql": result.get("sql"),
            "rows": rows,
            "execution_seconds": result.get("execution_seconds"),
            "repair_attempts": result.get("repair_attempts", 0),
        })
        if query_key_flags[index - 1]:
            for row in rows:
                lower_keys = {str(key).casefold(): key for key in row}
                dataset_key = lower_keys.get("dataset_id")
                match_key = lower_keys.get("match_id")
                if dataset_key is None or match_key is None:
                    raise ValueError(
                        f"Bundled query '{name}' declared match keys but returned neither dataset_id nor match_id."
                    )
                dataset_id, match_id = row.get(dataset_key), row.get(match_key)
                if dataset_id is None or match_id is None:
                    raise ValueError(f"Bundled query '{name}' returned a null merge key.")
                key = (str(dataset_id), str(match_id))
                target = keyed.setdefault(key, {"dataset_id": key[0], "match_id": key[1]})
                payload = {
                    str(column): value for column, value in row.items()
                    if column not in {dataset_key, match_key}
                }
                target.setdefault(name, []).append(payload)

    if all_keyed:
        result_rows = [keyed[key] for key in sorted(keyed)]
        bundle_mode = "keyed"
    else:
        # Preserve query boundaries. Combining unrelated aggregates positionally
        # would imply a relationship the SQL did not establish.
        result_rows = [
            {"_query_name": item["name"], **row}
            for item in query_results
            for row in item["rows"]
        ]
        bundle_mode = "independent"

    return {
        "sql": json.dumps([item["sql"] for item in query_results], ensure_ascii=False),
        "rows": result_rows,
        "query_results": query_results,
        "bundle_mode": bundle_mode,
        "execution_seconds": round(total_seconds, 3),
        "dataset_scope": dataset_scope,
        "query_plan": plan,
        "repair_attempts": sum(int(item.get("repair_attempts") or 0) for item in query_results),
    }


_PLAYER_METRIC_PHRASES = {
    "batter_runs": "batting runs",
    "bowler_wickets": "bowler-credited wickets",
    "matches_played": "distinct matches played",
    "strike_rate": "batting strike rate",
    "economy_rate": "bowling economy rate",
}


def _player_candidate_for_reply(reply: str, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Resolve a short clarification answer only against the offered candidates."""
    from backend.entities.resolver import normalize_key

    answer = normalize_key(reply)
    if not answer:
        return None
    matching: list[dict[str, Any]] = []
    for candidate in candidates:
        labels = [
            candidate.get("canonical_name"),
            *(candidate.get("scorecard_labels") or []),
            *(candidate.get("matched_aliases") or []),
        ]
        if answer in {normalize_key(str(label)) for label in labels if label}:
            matching.append(candidate)
    return matching[0] if len(matching) == 1 else None


def _previous_player_metric(history: list[dict[str, Any]], before_index: int) -> str | None:
    """Recover only the metric from the immediately relevant successful player answer."""
    supported = set(_PLAYER_METRIC_PHRASES)
    for item in reversed(history[:before_index]):
        if item.get("role") != "assistant" or not item.get("sql") or not item.get("rows"):
            continue
        plan = item.get("query_plan") or {}
        if plan.get("route") != "sql" and plan.get("route") != "hybrid":
            continue
        operation = plan.get("operation")
        if plan.get("entity_type") != "player" and operation not in {
            "player_runs", "player_wickets", "player_matches", "player_strike_rate", "player_economy_rate",
        }:
            continue
        metric = plan.get("metric")
        if metric in supported:
            return str(metric)
        columns = {str(key).casefold() for row in item["rows"][:3] for key in row}
        sql = str(item.get("sql") or "").casefold()
        if "total_wickets" in columns or "sum(bowler_wickets)" in sql:
            return "bowler_wickets"
        if "total_runs" in columns or "sum(batter_runs)" in sql:
            return "batter_runs"
        if "matches_played" in columns or "count(distinct" in sql:
            return "matches_played"
        if "strike_rate" in columns or "strike_rate" in sql:
            return "strike_rate"
        if "economy_rate" in columns or "economy_rate" in sql:
            return "economy_rate"
    return None


def _explicit_metric_in_question(question: str) -> bool:
    return bool(re.search(
        r"\b(runs?|scor(?:e|ed|ing)|wickets?|matches|games|appearances|strike rate|economy(?: rate)?)\b",
        question, re.I,
    ))


def _run_chat_impl(
    question: str,
    mode: str = "quick",
    history: list[dict[str, Any]] | None = None,
    dataset_scope: str = "all",
    request_id: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    request_id = request_id or str(uuid.uuid4())
    history = history or []

    datasets = db.list_datasets()
    has_tables = bool(datasets) or bool(db.list_tables("cricket"))
    resolved_scope = dataset_store.resolve_dataset_scope(dataset_scope, question)
    has_documents = any(
        item.get("status") == "ready"
        and item.get("kind") == "document"
        and (
            resolved_scope == "all"
            or item.get("dataset_scope", "all") in {"all", resolved_scope}
        )
        for item in db.list_documents("cricket")
    )

    # A direct short reply to a planner clarification is a constraint value,
    # not a new standalone question. Resolve it only against the candidates the
    # assistant just offered, and reconstruct the clarified request without
    # carrying unrelated entities or scope from older turns.
    planning_question = question
    clarification_player_hint: dict[str, Any] | None = None
    clarification_metric: str | None = None
    available_competitions = sorted({
        str(value) for dataset in datasets for value in dataset.get("competitions", [])
    })
    player_followup = _resolve_player_metric_followup(
        question, history, available_competitions,
    )
    followup_player_hint = None
    inherited_followup_competition = None
    if player_followup:
        planning_question = player_followup["resolved_question"]
        followup_player_hint = player_followup["player_hint"]
        inherited_followup_competition = player_followup["inherited_competition"]
        logger.info(
            "PLAYER_METRIC_FOLLOWUP_RESOLVED original=%r rewritten=%r player=%s competition=%s",
            question, planning_question,
            followup_player_hint.get("canonical_name"), inherited_followup_competition,
        )
    if history and len(question.split()) <= 4:
        from backend.entities.resolver import resolve_competition
        answer_index = next((
            index for index in range(len(history) - 1, -1, -1)
            if history[index].get("role") == "assistant"
            and (history[index].get("query_plan") or {}).get("operation") == "clarification"
        ), None)
        if answer_index is not None:
            clarification = history[answer_index]
            previous_index = next((
                index for index in range(answer_index - 1, -1, -1)
                if history[index].get("role") == "user"
            ), None)
            previous = history[previous_index] if previous_index is not None else None
            clarification_plan = clarification.get("query_plan") or {}
            clarification_filters = clarification_plan.get("filters") or {}
            candidates = clarification_filters.get("player_candidates") or []
            chosen_player = (
                _player_candidate_for_reply(question, candidates)
                if isinstance(candidates, list) else None
            )
            if chosen_player and previous:
                source_question = str(
                    clarification_filters.get("clarification_source_question")
                    or previous.get("content") or ""
                ).strip()
                ambiguous_text = str(clarification_filters.get("clarification_player_text") or "").strip()
                canonical = str(chosen_player.get("canonical_name") or "").strip()
                if ambiguous_text and canonical:
                    pattern = r"(?<!\w)" + re.escape(ambiguous_text) + r"(?!\w)"
                    source_question = re.sub(pattern, canonical, source_question, flags=re.I)
                if canonical:
                    planning_question = source_question or f"Player: {canonical}"
                    if not _explicit_metric_in_question(planning_question) and previous_index is not None:
                        clarification_metric = _previous_player_metric(history, previous_index)
                        if clarification_metric:
                            planning_question += (
                                "; requested statistic: "
                                + _PLAYER_METRIC_PHRASES[clarification_metric]
                            )
                    clarification_player_hint = {
                        "canonical_name": canonical,
                        "person_id": chosen_player.get("person_id"),
                        "scorecard_labels": chosen_player.get("scorecard_labels") or [canonical],
                        "matched_text": canonical,
                        "matched_by": "clarification_candidate",
                        "confidence": 1.0,
                        "provenance": clarification_filters.get("identity_provenance"),
                    }
                    logger.info(
                        "CLARIFICATION_PLAYER_RESOLVED original=%r rewritten=%r metric=%s",
                        question, planning_question, clarification_metric,
                    )
            if not clarification_player_hint and previous:
                competition = resolve_competition(question, [
                    str(value) for dataset in datasets for value in dataset.get("competitions", [])
                ])
                if competition:
                    planning_question = f"{previous.get('content', '').strip()} in {competition}"
                    logger.info("CLARIFICATION_VALUE_RESOLVED original=%r rewritten=%r", question, planning_question)

    from backend.entities.resolver import extract_player_from_question
    player_hint = (
        followup_player_hint
        or clarification_player_hint
        or extract_player_from_question(planning_question, resolved_scope)
    )
    if player_hint and player_hint.get("matched_text") and player_hint.get("canonical_name"):
        planning_question = re.sub(
            re.escape(str(player_hint["matched_text"])),
            str(player_hint["canonical_name"]),
            planning_question,
            flags=re.IGNORECASE,
        )

    # The normal path is an LLM-selected evidence tool.  The legacy structured
    # planner remains only as a local-model resilience fallback, so new question
    # shapes are not silently coerced into a nearby hand-written operation.
    plan_started = time.perf_counter()
    planner_history = [] if clarification_player_hint else history
    if player_hint and player_hint.get("ambiguous"):
        from backend.query.models import QueryPlan
        candidates = player_hint.get("candidates") or []
        candidate_labels = [
            str(item.get("canonical_name"))
            for item in candidates if isinstance(item, dict) and item.get("canonical_name")
        ]
        plan_obj = QueryPlan(
            original_question=question,
            resolved_question=question,
            route="general",
            operation="clarification",
            clarification=(
                "I found multiple imported players matching that name: "
                + ", ".join(f"**{label}**" for label in candidate_labels[:8])
                + ". Which player do you mean?"
            ),
            confidence=1.0,
            parser="cricsheet_people_register",
            filters={
                "player_candidates": candidates,
                "entity_resolution": player_hint.get("matched_by"),
                "clarification_source_question": planning_question,
                "clarification_player_text": player_hint.get("matched_text"),
                "identity_provenance": player_hint.get("provenance"),
            },
            execution_mode="identity_resolution",
            tool_action="clarify",
        )
    else:
        plan_obj = build_tool_plan(
            planning_question,
            history=planner_history,
            dataset_scope=resolved_scope,
            has_tables=has_tables,
            has_documents=has_documents,
            player_hint=player_hint,
        )
        if clarification_metric and plan_obj and (
            plan_obj.route != "sql" or plan_obj.planner_queries
        ):
            logger.info(
                "CLARIFICATION_PLAN_REQUIRES_SINGLE_PLAYER_METRIC route=%s bundled=%s",
                plan_obj.route, bool(plan_obj.planner_queries),
            )
            plan_obj = None
        if plan_obj is None:
            plan_obj = build_query_plan(
                planning_question,
                planner_history,
                has_documents=has_documents,
                has_tables=has_tables,
                use_llm_fallback=True,
                dataset_scope=resolved_scope,
            )
            plan_obj.execution_mode = "legacy_resilience_fallback"
    if planning_question != question:
        plan_obj.original_question = question
        plan_obj.resolved_question = planning_question
    if clarification_player_hint:
        plan_obj.context_used = True
        plan_obj.slot_sources["entity"] = "clarification_reply"
        if clarification_metric:
            plan_obj.slot_sources["metric"] = "conversation"
    if followup_player_hint:
        plan_obj.context_used = True
        plan_obj.slot_sources["entity"] = "recent_sql_result"
        if inherited_followup_competition:
            plan_obj.slot_sources["competition"] = "recent_sql_result"
    plan = plan_obj.to_dict()
    resolved_question = plan_obj.resolved_question
    log_event(
        logger, "QUERY_PLAN_READY", request_id=request_id, mode=mode,
        route=plan.get("route"), operation=plan.get("operation"), metric=plan.get("metric"),
        entity=plan.get("entity"), competition=plan.get("competition"),
        format=plan.get("format"), season=plan.get("season"),
        parser=plan.get("parser"), confidence=plan.get("confidence"),
        filters=plan.get("filters") or {}, group_by=plan.get("group_by"),
        rank=plan.get("rank"), limit=plan.get("limit"),
        context_used=plan.get("context_used"),
        tool_action=plan.get("tool_action"), planner_reason=plan.get("planner_reason"),
        elapsed_ms=round((time.perf_counter() - plan_started) * 1000, 2),
        original_question=str(plan.get("original_question") or question)[:400],
        resolved_question=resolved_question[:400],
    )
    if plan.get("parser") == "unavailable_competition_scope":
        log_event(
            logger, "COMPETITION_SCOPE_UNAVAILABLE", request_id=request_id, mode=mode,
            requested_competition=(plan.get("filters") or {}).get("requested_competition"),
            available_competitions=sorted({
                str(value) for dataset in db.list_datasets()
                for value in dataset.get("competitions", []) if str(value).strip()
            }),
            context_merge_blocked=True,
        )

    missing_competition, available_competitions = _validate_plan_competition(plan, resolved_scope)
    if missing_competition:
        answer = (
            f"The requested competition '{missing_competition}' is not present in the selected dataset scope. "
            f"Available competitions: {', '.join(available_competitions) if available_competitions else 'none'}."
        )
        log_event(
            logger, "COMPETITION_SCOPE_REJECTED", request_id=request_id,
            requested_competition=missing_competition,
            available_competitions=available_competitions,
            dataset_scope=resolved_scope,
        )
        log_event(
            logger, "ANSWER_STAGE_COMPLETE", request_id=request_id,
            route=plan.get("route"), operation=plan.get("operation"),
            answer_chars=len(answer), answer_preview=answer[:800],
        )
        log_event(
            logger, "FINAL_ANSWER_VALIDATION", request_id=request_id,
            status="scope_rejected", route=plan.get("route"),
            operation=plan.get("operation"), competition=missing_competition,
        )
        log_event(
            logger, "CHAT_COMPLETE", request_id=request_id, mode=mode,
            route=plan.get("route") or "general", operation=plan.get("operation"),
            competition=missing_competition, dataset_scope=resolved_scope,
            elapsed_seconds=round(time.perf_counter() - started, 2),
            sql_executed=False, rag_sources=0, answer_validation="scope_rejected",
        )
        return {
            "answer": answer, "mode": mode, "route": plan.get("route") or "general", "sql": None,
            "rows": [], "sources": [], "tasks": [], "warnings": ["Competition filter did not match the imported registry."],
            "dataset_scope": resolved_scope, "execution_seconds": round(time.perf_counter() - started, 2),
            "request_id": request_id, "resolved_question": resolved_question, "query_plan": plan,
            "provenance": {
                "answer_source": "live_competition_registry",
                "validation": "scope_rejected",
                "execution_mode": plan.get("execution_mode", "deterministic"),
                "slot_sources": plan.get("slot_sources") or {},
                "sql_executed": False,
                "source_count": 0,
            },
        }

    route = "general" if plan_obj.clarification else plan_obj.route
    sql_result: dict[str, Any] | None = None
    sources: list[dict[str, Any]] = []
    warnings: list[str] = []
    tasks: list[dict[str, str]] = []

    if plan_obj.clarification:
        warnings.append(plan_obj.clarification)

    logger.info(
        "CHAT_START request_id=%s mode=%s route=%s operation=%s metric=%s entity=%s competition=%s scope=%s question=%r",
        request_id, mode, route, plan.get("operation"), plan.get("metric"), plan.get("entity"),
        plan.get("competition"), resolved_scope, resolved_question[:240],
    )

    if not plan_obj.clarification and route in {"sql", "hybrid"}:
        sql_started = time.perf_counter()
        try:
            if plan.get("planner_queries"):
                sql_result = _run_planner_query_bundle(
                    plan, resolved_question, history, resolved_scope, request_id
                )
            else:
                sql_result = nl2sql.run_nl2sql(
                    resolved_question,
                    history=history,
                    dataset_scope=resolved_scope,
                    request_id=request_id,
                    query_plan=plan,
                    sql_override=plan.get("planner_sql"),
                )
            log_event(
                logger, "SQL_STAGE_COMPLETE", request_id=request_id, success=True,
                operation=plan.get("operation"), competition=plan.get("competition"),
                rows=len(sql_result.get("rows", [])), elapsed_ms=round((time.perf_counter() - sql_started) * 1000, 2),
                query_count=len(sql_result.get("query_results") or [sql_result]),
                sql_preview=str(sql_result.get("sql") or "")[:1600],
                result_preview=(sql_result.get("rows") or [])[:12],
            )
        except Exception as exc:
            logger.exception("NL2SQL_FAILED request_id=%s operation=%s", request_id, plan.get("operation"))
            log_event(logger, "SQL_STAGE_COMPLETE", request_id=request_id, success=False,
                      operation=plan.get("operation"), error=str(exc),
                      elapsed_ms=round((time.perf_counter() - sql_started) * 1000, 2))
            warnings.append(f"SQL analysis failed: {exc}")

    if not plan_obj.clarification and route in {"rag", "hybrid"}:
        rag_started = time.perf_counter()
        try:
            retrieval_question = plan.get("retrieval_query") or resolved_question
            sources = _retrieve(retrieval_question, mode, request_id, resolved_scope)
            if not sources:
                warnings.append("No relevant passages were retrieved from the uploaded cricket documents.")
            requested_formats = detect_requested_formats(resolved_question)
            if len(requested_formats) >= 2:
                missing_formats = [
                    fmt for fmt in requested_formats
                    if not any(source.get("requested_format") == fmt for source in sources)
                ]
                if missing_formats:
                    warnings.append(
                        "Format comparison is incomplete; no relevant indexed evidence was found for: "
                        + ", ".join(missing_formats)
                    )
            log_event(
                logger, "RAG_STAGE_COMPLETE", request_id=request_id, success=True,
                requested_formats=requested_formats, source_count=len(sources),
                source_sections=[{
                    "document_id": item.get("document_id"),
                    "filename": item.get("filename"), "page": item.get("page_number"),
                    "section": item.get("section"), "format": item.get("requested_format"),
                    "score": item.get("score"),
                    "content_preview": re.sub(r"\s+", " ", str(item.get("content") or ""))[:700],
                } for item in sources[:24]],
                elapsed_ms=round((time.perf_counter() - rag_started) * 1000, 2),
            )
        except Exception as exc:
            logger.exception("RAG_RETRIEVAL_FAILED request_id=%s", request_id)
            log_event(logger, "RAG_STAGE_COMPLETE", request_id=request_id, success=False,
                      error=str(exc), elapsed_ms=round((time.perf_counter() - rag_started) * 1000, 2))
            warnings.append(f"Document retrieval failed: {exc}")

    answer_started = time.perf_counter()
    answer_validation = "not_applicable"
    answer_source = "unknown"
    if plan_obj.clarification:
        answer = plan_obj.clarification
        answer_source = "planner_clarification"
    elif route == "general" and plan.get("operation") == "player_identity" and plan.get("entity"):
        from backend.entities.resolver import player_identity_record
        identity_record = player_identity_record(str(plan["entity"])) or {}
        answer = format_player_identity_answer(str(plan["entity"]))
        answer_source = "curated_player_identity_registry"
        answer_validation = "curated_alias_registry_passed"
        log_event(
            logger, "PLAYER_IDENTITY_RESOLVED", request_id=request_id,
            scorecard_label=plan.get("entity"), full_name=identity_record.get("full_name"),
            nicknames=identity_record.get("nicknames", []),
            provenance=identity_record.get("provenance", "not_found"),
            verification_status=identity_record.get("verification_status", "unknown"),
            source_note=identity_record.get("source_note", ""),
        )
    elif route == "general" and plan.get("operation") == "dataset_inventory":
        answer = _format_dataset_inventory()
        answer_source = "live_dataset_registry"
        answer_validation = "live_dataset_registry_passed"
        log_event(logger, "DATASET_INVENTORY_RENDERED", request_id=request_id,
                  datasets=len(db.list_datasets()), documents=len(db.list_documents("cricket")))
    elif route == "general" and plan.get("operation") == "capability_question":
        answer = _format_capability_answer()
        answer_source = "application_capability_metadata"
        answer_validation = "live_capability_metadata_passed"
    elif route == "general" and plan.get("operation") == "competition_distinction":
        answer = _format_competition_distinction(plan)
        answer_source = "live_competition_registry"
        answer_validation = "live_competition_registry_passed"
        log_event(logger, "COMPETITION_DISTINCTION_ACKNOWLEDGED", request_id=request_id,
                  competitions=(plan.get("filters") or {}).get("competitions", []))
    elif route == "general" and plan.get("operation") == "greeting":
        answer = _format_runtime_overview()
        answer_source = "live_runtime_metadata"
        answer_validation = "live_runtime_metadata_passed"
    elif route == "general":
        answer = _general_answer(resolved_question, history, mode, plan)
        answer_source = "local_llm_general_response"
    elif sql_result and not sources:
        answer = format_sql_answer(plan, sql_result)
        answer_source = "executed_sql_rows_deterministic_renderer"
    elif sources:
        # Retrieval is not the answer: the model must compose an explanation from
        # the cited passages.  A generic extractive response remains a labelled
        # fallback only if validation rejects or cannot obtain a synthesis.
        answer = _synthesise(resolved_question, history, route, sql_result, sources, mode)
        answer_source = "retrieved_document_evidence_llm_synthesis"
        valid, reason = validate_rag_answer(resolved_question, answer, sources)
        log_event(logger, "RAG_ANSWER_VALIDATION", request_id=request_id,
                  valid=valid, reason=reason, sources=len(sources))
        if valid:
            answer_validation = "citation_and_numeric_checks_passed"
        else:
            fallback = render_deterministic_rag_answer(resolved_question, sources)
            if fallback is not None:
                answer = fallback
                answer_source = "retrieved_document_evidence_extractive_fallback"
                answer_validation = f"generated_answer_rejected:{reason}"
            else:
                answer_validation = "withheld_unverified_rag_answer"
                answer = (
                    "I retrieved relevant document passages, but I could not verify every factual claim "
                    "and citation in the drafted answer. I am withholding the unverified explanation "
                    "rather than risk giving you an incorrect rule. Please narrow the question to a "
                    "specific clause or format."
                )
    elif sql_result:
        answer = format_sql_answer(plan, sql_result)
        answer_source = "executed_sql_rows_deterministic_renderer"
    elif route == "rag":
        requested_formats = detect_requested_formats(resolved_question)
        if requested_formats:
            answer = (
                "I couldn't find relevant playing-conditions evidence for "
                + ", ".join(requested_formats)
                + ". I will not substitute a document for another format. Upload the appropriate "
                "format-specific playing conditions or an applicable global Laws of Cricket document."
            )
        else:
            answer = "I couldn't find relevant passages in the indexed cricket documents for this question."
        answer_source = "retrieval_failure_or_no_evidence"
    else:
        answer = (
            "I could not verify this result from the imported data. Please check the requested "
            "player, competition, or metric against the available dataset and try again."
            if warnings and any("SQL analysis failed" in warning for warning in warnings)
            else "The query could not be completed with the currently available data or documents."
        )
        answer_source = "no_execution_evidence"

    log_event(
        logger, "ANSWER_STAGE_COMPLETE", request_id=request_id,
        operation=plan.get("operation"), route=route, mode=mode,
        answer_source=answer_source,
        sql_result_rows=len((sql_result or {}).get("rows") or []),
        rag_source_count=len(sources),
        answer_chars=len(answer), answer_preview=answer[:1200],
        elapsed_ms=round((time.perf_counter() - answer_started) * 1000, 2),
    )

    # SQL answer contract: never let a renderer relabel results with another
    # competition. Fall back to the deterministic plan-aware renderer if needed.
    if sql_result:
        from backend.entities.resolver import resolve_competitions
        answer_competitions = resolve_competitions(answer, available_competitions)
        expected_competition = str(plan.get("competition") or "").casefold()
        wrong_competition_label = bool(
            expected_competition
            and any(name.casefold() != expected_competition for name in answer_competitions)
        )
        from backend.services.nl2sql import sql_enforces_competition
        missing_sql_filter = bool(
            plan.get("competition")
            and not sql_enforces_competition(str(sql_result.get("sql") or ""), str(plan["competition"]))
        )
        if wrong_competition_label or missing_sql_filter:
            log_event(logger, "ANSWER_CONTRACT_VIOLATION", request_id=request_id,
                      reason="competition_label_mismatch" if wrong_competition_label else "sql_scope_mismatch",
                      planned_competition=plan.get("competition"),
                      sql_preview=str(sql_result.get("sql") or "")[:1000])
            answer = format_sql_answer(plan, sql_result)
            answer_validation = "recovered_with_deterministic_renderer"
        else:
            answer_validation = "passed"
    log_event(logger, "FINAL_ANSWER_VALIDATION", request_id=request_id,
              status=answer_validation, route=route, operation=plan.get("operation"),
              competition=plan.get("competition"), warning_count=len(warnings))

    if mode == "deep":
        tasks = [
            {"task": "Parse the question and resolve conversation context", "status": "completed"},
            {"task": "Validate the structured query plan", "status": "completed" if plan_obj.confidence >= 0.6 else "low_confidence"},
        ]
        if route in {"sql", "hybrid"}:
            tasks.append({
                "task": "Compile, validate and execute the structured SQL plan",
                "status": "completed" if sql_result else "failed_or_insufficient_evidence",
            })
        if route in {"rag", "hybrid"}:
            tasks.append({
                "task": "Retrieve and rank evidence with format-aware filtering",
                "status": "completed" if sources else "insufficient_evidence",
            })
        tasks.append({
            "task": "Check evidence sufficiency and prepare the response",
            "status": "completed" if sql_result or sources or route == "general" else "skipped",
        })

    elapsed = round(time.perf_counter() - started, 2)
    log_event(
        logger, "CHAT_COMPLETE", request_id=request_id, mode=mode, route=route,
        operation=plan.get("operation"), competition=plan.get("competition"),
        dataset_scope=resolved_scope, elapsed_seconds=elapsed,
        sql_executed=bool(sql_result), sql_rows=len((sql_result or {}).get("rows", [])),
        rag_sources=len(sources), warnings=warnings, answer_validation=answer_validation,
    )
    return {
        "answer": answer,
        "mode": mode,
        "route": route,
        "sql": (sql_result or {}).get("sql"),
        "rows": (sql_result or {}).get("rows", []),
        "sources": sources,
        "tasks": tasks,
        "warnings": warnings,
        "dataset_scope": resolved_scope,
        "execution_seconds": elapsed,
        "request_id": request_id,
        "resolved_question": resolved_question,
        "query_plan": plan,
        "provenance": {
            "answer_source": answer_source,
            "validation": answer_validation,
            "execution_mode": plan.get("execution_mode", "deterministic"),
            "slot_sources": plan.get("slot_sources") or {},
            "dataset_scope": resolved_scope,
            "sql_executed": bool(sql_result),
            "source_count": len(sources),
        },
    }


def run_chat(
    question: str,
    mode: str = "quick",
    history: list[dict[str, Any]] | None = None,
    dataset_scope: str = "all",
    request_id: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Run one chat request with correlation context attached to every log record."""
    request_id = request_id or str(uuid.uuid4())
    with bind_log_context(request_id=request_id, conversation_id=conversation_id, mode=mode):
        return _run_chat_impl(
            question, mode, history, dataset_scope=dataset_scope, request_id=request_id
        )
