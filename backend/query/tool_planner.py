"""LLM-first planner that selects safe evidence tools instead of answering questions.

The model is intentionally limited to a small JSON action contract.  It receives
the live schema and recent executed evidence, but it cannot query a database or
write an answer itself.  The graph validates and executes its selected tool.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from backend import db
from backend.config import settings
from backend.query.models import QueryPlan
from backend.services import dataset_store
from backend.services.llm import chat

logger = logging.getLogger("cricket.tool_planner")

_ACTIONS = {"sql", "rag", "clarify", "general"}


def _history_evidence(history: list[dict[str, Any]] | None) -> str:
    """Keep recent evidence visible without treating it as an instruction."""
    rows: list[str] = []
    for item in (history or [])[-6:]:
        role = str(item.get("role") or "user").upper()
        content = str(item.get("content") or "").strip()[:450]
        if content:
            rows.append(f"{role}: {content}")
        if item.get("sql"):
            rows.append("EXECUTED_SQL: " + str(item["sql"])[:700])
        if item.get("rows"):
            rows.append("EXECUTED_ROWS: " + json.dumps(item["rows"][:4], default=str)[:700])
        if item.get("semantic_summary"):
            rows.append("SEMANTIC_SUMMARY: " + json.dumps(item["semantic_summary"], default=str)[:600])
        if item.get("sources"):
            labels = [
                {"file": source.get("filename"), "page": source.get("page_number"), "section": source.get("section")}
                for source in item["sources"][:3]
            ]
            rows.append("CITED_SOURCES: " + json.dumps(labels, default=str))
    return "\n".join(rows)[-settings.max_history_chars:]


def _catalogue(dataset_scope: str) -> str:
    schema = dataset_store.schema_context(dataset_scope)
    documents = [
        {
            "filename": item.get("filename"),
            "format": item.get("format_scope"),
            "pages": item.get("page_count"),
        }
        for item in db.list_documents("cricket")
        if item.get("status") == "ready"
    ]
    return (
        schema[:settings.llm_tool_planner_max_schema_chars]
        + "\nIndexed documents: "
        + json.dumps(documents, ensure_ascii=False)
    )


def _clean_sql(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", value.strip(), flags=re.I)
    sql = re.sub(r"^sql\s*:\s*", "", sql, flags=re.I).strip().rstrip(";")
    return sql if sql else None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes"}
    return bool(value)


def build_tool_plan(
    question: str,
    *,
    history: list[dict[str, Any]] | None,
    dataset_scope: str,
    has_tables: bool,
    has_documents: bool,
    player_hint: dict[str, Any] | None = None,
) -> QueryPlan | None:
    """Return a constrained execution plan, or ``None`` when fallback is needed."""
    if not settings.llm_tool_planner_enabled:
        return None

    tools = []
    if has_tables:
        tools.append("sql: emit exactly one read-only DuckDB SELECT using only the supplied schema")
    if has_documents:
        tools.append("rag: emit a focused retrieval_query for the indexed documents")
    tools.extend([
        "clarify: ask one concise question only when the reference or required data is genuinely ambiguous",
        "general: only for greetings or questions about this workspace's capabilities",
    ])
    player_context = "(none)"
    if player_hint:
        player_context = json.dumps(player_hint, ensure_ascii=False)

    prompt = f"""You are the planning layer of a cricket data assistant. You never answer the user.
Choose exactly one tool action from: {', '.join(tools)}.

Return one JSON object only with this schema:
{{"action":"sql|rag|clarify|general","sql":"SELECT ... or null","retrieval_query":"text or null","clarification":"text or null","reason":"short evidence-grounded reason","uses_context":true|false}}

Rules:
- For an analytical question, prefer sql. Generate SQL from the live schema, not from assumed cricket knowledge.
- For rules, laws, playing conditions, or definitions, prefer rag.
- Never invent columns, competition names, match results, player identity, or document content.
- Use recent conversation evidence only when the latest question clearly refers to it. Do not inherit filters merely because a prior turn had them.
- If multiple prior entities could be meant, use clarify.
- Do not ask for a season merely because the dataset spans multiple seasons when an all-record
  aggregate answers the question. Ask only when the requested scope or identity is ambiguous.
- SQL must be one SELECT/CTE statement only; no markdown, comments, DDL/DML, filesystem/network functions, or external tables.
- When a requested field is absent from the schema, use clarify and explain the data limitation.
- For a head-to-head query, treat either team order as the same pairing.  If more than one
  match remains after the supplied filters and the user did not identify a fixture/date/stage,
  use clarify rather than silently choosing one.

Schema semantics:
- matches.match_id is the provider's source-record identifier; never treat it as the user's
  fixture number.
- matches.event_match_number is the event fixture number used by phrases such as "match 45".
- matches.event_stage identifies stages such as Final, Eliminator or Qualifier.  Use it for
  final/playoff questions when it is present.
- matches.team1, matches.team2 and matches.winner are match-level fields. A pairing must match
  either team order, and a winner is a result for that particular match—not a career win total.
- deliveries are ball-level rows. Use matches for fixture/results and deliveries for ball, batting
  or bowling aggregates.
- For batting totals/rankings use deliveries.batter and SUM(deliveries.batter_runs).
- For bowling wicket totals/rankings use deliveries.bowler and SUM(deliveries.bowler_wickets).
  Never use batter, player_out, or is_wicket as the wicket-taker identity/metric.
- A successful aggregate with a NULL value is not evidence of a result. Use the resolved source
  player label below when present; do not substitute the display name from the question.
- When RESOLVED PLAYER LABEL includes a person_id, filter player analytics using
  deliveries.batter_person_id or deliveries.bowler_person_id as appropriate. Do not replace that
  stable identifier with a guessed scorecard label.
- Planner SQL may reference exactly one physical table, either matches or deliveries. Do not use
  JOIN, EXISTS, IN (SELECT ...), or a cross-table subquery. Cross-table dependencies are handled
  by orchestration before this planner call.

LIVE CATALOGUE AND SCHEMA:
{_catalogue(dataset_scope)}

RESOLVED PLAYER LABEL (data/alias-derived; may be absent):
{player_context}

RECENT CONVERSATION EVIDENCE:
{_history_evidence(history) or '(none)'}

LATEST QUESTION:
{question}
"""
    try:
        raw = chat(
            [
                {"role": "system", "content": "Return valid JSON only. You plan safe evidence tools; you do not answer."},
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
            temperature=0.0,
            think=False,
            timeout_seconds=settings.llm_tool_planner_timeout_seconds,
            num_predict=320,
        )
        payload = json.loads(str(raw).strip())
    except Exception:
        logger.info("TOOL_PLANNER_UNAVAILABLE_OR_INVALID", exc_info=True)
        return None
    if not isinstance(payload, dict) or str(payload.get("action") or "").lower() not in _ACTIONS:
        logger.info("TOOL_PLANNER_REJECTED invalid_action=%r", payload)
        return None

    action = str(payload["action"]).lower()
    reason = str(payload.get("reason") or "").strip()[:500] or None
    uses_context = bool(history) and _as_bool(payload.get("uses_context"))
    from backend.entities.resolver import resolve_competitions
    available_competitions = sorted({
        str(competition)
        for dataset in db.list_datasets()
        if dataset_scope == "all" or dataset.get("dataset_id") == dataset_scope
        for competition in dataset.get("competitions", [])
    })
    mentioned_competitions = resolve_competitions(question, available_competitions)
    common = {
        "original_question": question,
        "resolved_question": question,
        "confidence": 0.9,
        "parser": "llm_tool_planner",
        "context_used": uses_context,
        "execution_mode": "llm_tool_planner",
        "tool_action": action,
        "planner_reason": reason,
        "competition": mentioned_competitions[0] if len(mentioned_competitions) == 1 else None,
    }
    if action == "sql":
        sql = _clean_sql(payload.get("sql"))
        if not sql:
            return None
        entity = str(player_hint.get("canonical_name") or "").strip() if player_hint else None
        entity_filters = {"entity_resolution": player_hint.get("matched_by")} if player_hint else {}
        if player_hint and player_hint.get("person_id"):
            entity_filters["player_person_id"] = str(player_hint["person_id"])
        return QueryPlan(
            route="sql", operation="tool_sql", metric="ad_hoc_analytics",
            entity_type="player" if entity else None,
            entity=entity or None,
            filters=entity_filters,
            planner_sql=sql, **common,
        )
    if action == "rag":
        retrieval_query = str(payload.get("retrieval_query") or question).strip()
        return QueryPlan(
            route="rag", operation="document_question",
            retrieval_query=retrieval_query[:4_000], **common,
        )
    if action == "clarify":
        clarification = str(payload.get("clarification") or "").strip()
        if not clarification:
            return None
        return QueryPlan(route="general", operation="clarification", clarification=clarification[:700], **common)
    return QueryPlan(route="general", operation="general_question", **common)
