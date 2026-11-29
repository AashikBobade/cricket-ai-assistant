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
from backend.query.answer import format_sql_answer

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
        from backend.entities.resolver import resolve_competition
        registry = [
            str(value)
            for dataset in db.list_datasets()
            for value in dataset.get("competitions", [])
        ]
        competition = resolve_competition(prior_sql_question, registry)
        if competition and competition.casefold() == "indian premier league":
            competition_label = "IPL (Indian Premier League)"
        else:
            competition_label = competition
        scope_hint = f" in {competition_label}" if competition_label else " in the selected dataset scope"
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
    # Retrieve a fuller set for a single-format rule question; keep comparisons
    # balanced per format so one document cannot dominate the synthesis context.
    if len(formats_to_search) > 1:
        per_format_cap = 5 if mode == "quick" else 6
    else:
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
        qualifier = " in the IPL data" if re.search(r"\bipl\b|indian premier league", question, re.I) else ""
        return (
            f"There are **{count:,} distinct team names**{qualifier} {scope_text}. "
            "This counts names exactly as recorded in the match data; historical name changes "
            "may represent the same franchise under more than one name."
        )

    if all("team" in row and set(row).issubset({"team"}) for row in rows):
        teams = [str(row["team"]) for row in rows if row.get("team")]
        if teams:
            qualifier = " in the IPL match data" if re.search(r"\bipl\b|indian premier league", question, re.I) else ""
            listing = "\n".join(f"{index}. {team}" for index, team in enumerate(teams, start=1))
            return (
                f"Found **{len(teams)} distinct team names**{qualifier} {scope_text}:\n\n{listing}\n\n"
                "These are source team labels; historical franchise renames may appear separately."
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
- Use only the supplied retrieved document excerpts for cricket-law and playing-condition claims.
- Never add plausible-sounding cricket rules from general memory.
- If the excerpts do not establish a requested detail, say so explicitly.
- Never describe a No ball as a valid ball. Never describe a Wide as a valid ball. Distinguish a delivery being bowled from a valid ball.
- For Wide-ball judgement, use clause 22.1; for call timing/signalling, use 22.2; for revocation, use 22.3.
  Clauses 21.12/21.13 only establish that a No ball overrides a Wide; they do not by themselves
  establish the full Wide judgement criteria or every scoring/counting rule.
- For Wide validity/over counting, cite clause 17.3 or the exact format-specific clause that
  explicitly states the rule. Do not infer it from a No-ball override clause.
- Do not turn "fielders not to encroach on the pitch" into a claim about crossing the boundary.
  If a retrieved clause only lists a cross-reference (such as clause 27.3 or 28.5), name the
  cross-reference but do not invent its detailed wording.
- When ODI clause 17.3 is among the retrieved excerpts, it explicitly excludes both No balls and
  Wides from valid balls; only valid balls count among the six balls of an over.
- When T20 clause 21.17 is among the retrieved excerpts, it explicitly says a No ball does not
  count as one of the over. Apply only the statement supported by the requested format's sources.
- A No ball overrides a Wide only when the relevant format's clause 21.12/21.13 is retrieved.
- Do not infer any other validity or over-counting rule beyond the exact retrieved clauses.
- Do not invent a fielder's actions or umpire procedure for a run-out unless the retrieved
  excerpts explicitly describe them.
- Cite each material document-based claim as [filename, page N, section]. If page is missing,
  say 'page unavailable'; never invent a page number.
- A document being uploaded does not mean it supports the answer; only cite supplied excerpts.
- A format-specific question may only use sources whose actual format_scope is that format or ALL_FORMATS.
- Never present T20/T20I playing conditions as ODI conditions, or ODI conditions as T20 conditions.
- For a T20-vs-ODI comparison, compare the independently retrieved source groups. If one group
  has no relevant evidence, say that the comparison is incomplete; do not fill the gap from the other format.
- Global documents marked ALL_FORMATS may be used for both formats, but identify them as global.
- If the user does not specify a format and retrieved sources are format-specific, name the format
  explicitly. Do not generalize a T20-only or ODI-only condition to all cricket.
- If a rulebook is missing for a requested format, do not use another format's rulebook as a substitute.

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


def run_chat(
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

    # One structured plan controls routing, filters, SQL compilation and RAG query text.
    plan_obj = build_query_plan(
        question,
        history,
        has_documents=has_documents,
        has_tables=has_tables,
        use_llm_fallback=True,
    )
    plan = plan_obj.to_dict()
    resolved_question = plan_obj.resolved_question
    missing_competition, available_competitions = _validate_plan_competition(plan, resolved_scope)
    if missing_competition:
        answer = (
            f"The requested competition '{missing_competition}' is not present in the selected dataset scope. "
            f"Available competitions: {', '.join(available_competitions) if available_competitions else 'none'}."
        )
        return {
            "answer": answer, "mode": mode, "route": "sql", "sql": None,
            "rows": [], "sources": [], "tasks": [], "warnings": ["Competition filter did not match the imported registry."],
            "dataset_scope": resolved_scope, "execution_seconds": round(time.perf_counter() - started, 2),
            "request_id": request_id, "resolved_question": resolved_question, "query_plan": plan,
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
        try:
            sql_result = nl2sql.run_nl2sql(
                resolved_question,
                history=history,
                dataset_scope=resolved_scope,
                request_id=request_id,
                query_plan=plan,
            )
        except Exception as exc:
            logger.exception("NL2SQL_FAILED request_id=%s operation=%s", request_id, plan.get("operation"))
            warnings.append(f"SQL analysis failed: {exc}")

    if not plan_obj.clarification and route in {"rag", "hybrid"}:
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
        except Exception as exc:
            logger.exception("RAG_RETRIEVAL_FAILED request_id=%s", request_id)
            warnings.append(f"Document retrieval failed: {exc}")

    if plan_obj.clarification:
        answer = plan_obj.clarification
    elif route == "general":
        answer = _general_answer(resolved_question, history, mode, plan)
    elif sql_result and not sources:
        answer = format_sql_answer(plan, sql_result)
    elif sql_result or sources:
        answer = _synthesise(resolved_question, history, route, sql_result, sources, mode)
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
    else:
        answer = "The query could not be completed with the currently available data or documents."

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
    logger.info(
        "CHAT_COMPLETE request_id=%s mode=%s route=%s operation=%s elapsed_s=%s sql=%s rows=%s sources=%s scope=%s",
        request_id, mode, route, plan.get("operation"), elapsed, bool(sql_result),
        len((sql_result or {}).get("rows", [])), len(sources), resolved_scope,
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
    }
