"""Cricket-aware NL2SQL with metric templates, schema grounding and SQL safety."""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

import sqlglot
from sqlglot import exp

from backend import db
from backend.cricket_formats import is_standard_overs_question
from backend.config import settings
from backend.services import dataset_store
from backend.services.llm import chat

logger = logging.getLogger("cricket.sql")

BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_ndjson", "parquet_scan", "csv_scan", "glob", "query", "query_table",
    "sqlite_scan", "postgres_scan", "http_get", "http_post", "read_text",
    "read_blob", "read_file", "read_xlsx", "copy", "pragma_version",
    "current_setting", "pg_read_file", "read_csv_auto",
}

def schema_context(dataset_scope: str = "all") -> tuple[str, set[str]]:
    """Return schema text and registered tables for compatibility with older callers.

    V1.2.x stores its schema and table registry in ``dataset_store``. Earlier test
    and extension code imported ``nl2sql.schema_context`` and expected the legacy
    ``(schema_text, allowed_table_names)`` pair. Keep that interface as a thin
    adapter so callers can continue to patch or consume it without bypassing the
    versioned dataset catalogue.
    """
    return (
        dataset_store.schema_context(dataset_scope),
        dataset_store.allowed_table_names(),
    )


CRICKET_SEMANTICS = """CRICKET METRIC DEFINITIONS — FOLLOW EXACTLY:
1. Batter runs: SUM(batter_runs). Never use SUM(total_runs) for an individual batter.
2. Team/innings runs: SUM(total_runs).
3. Balls faced: SUM(balls_faced). Wides are excluded; wicket deliveries are NOT excluded.
4. Strike rate: 100 * batter runs / balls faced.
5. Bowler wickets: SUM(bowler_wickets), already restricted to bowler-credited dismissals.
   Never count every is_wicket row as a bowler wicket; run outs are not credited to bowlers.
6. Bowler runs conceded: SUM(bowler_runs_conceded); byes and leg-byes are excluded.
7. Bowling economy rate: 6 * SUM(bowler_runs_conceded) / COUNT(*) FILTER
   (WHERE is_legal_delivery). Filter the bowler by bowler/bowler_person_id, never batter fields.
8. Team wins: group matches by matches.winner and COUNT(*) where winner IS NOT NULL.
9. Matches per competition: group by competition. This is NOT the same as team wins.
10. Never filter out wicket deliveries when calculating batter career/season runs.
11. Resolve competition labels against the imported competition catalogue. Use the exact
    canonical value exposed by the selected dataset scope; never assume a short alias
    is stored literally. Team alias normalization must be scoped to that competition.
12. Do not include or exclude Super Overs unless requested. State the scope if relevant.
13. Team lists/counts must consider BOTH matches.team1 and matches.team2.
14. A distinct team-name count is not necessarily a distinct franchise count: historical
    names/renames may appear as separate labels. Describe these as team names as recorded.
15. For player-team association, use deliveries.batting_team for batter appearances
    and deliveries.bowling_team for bowler appearances. Do not guess a current franchise.
16. Never invent columns. If required data is absent, explain the limitation.
"""

GENERIC_ANALYTICS_GUIDANCE = """GENERIC ANALYTICS GUIDE:
- Fours/sixes by a batter are deliveries where batter_runs = 4 / 6; do not use total_runs.
- Wides and no-balls are delivery counts using is_wide / is_no_ball = TRUE.
- For a season breakdown, select and GROUP BY season. For a player comparison, return one row per
  requested player and make every requested player filter explicit.
- "Last" or "latest" match refers to MAX(match_date) within the requested filters; return the
  matching match row(s), not an invented match summary.
"""



def _clean_sql(raw_sql: str) -> str:
    text = raw_sql.strip()
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^SQL\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().rstrip(";")


def _actual_competition(question: str, dataset_scope: str) -> str | None:
    """Resolve an explicitly scoped competition, avoiding registry I/O otherwise."""
    # Most deterministic templates intentionally aggregate across the selected
    # dataset scope. Only consult the registry when the prompt contains a scope cue.
    # This keeps simple questions (e.g. "Which team won the most matches?") free of
    # unrelated metadata database access.
    has_scope_cue = bool(
        re.search(r"\b(?:in|for|during|competition|tournament|league|cup|series)\b", question, re.I)
    )
    if not has_scope_cue:
        return None

    from backend.entities.resolver import resolve_competition_candidates

    available: list[str] = []
    for dataset in db.list_datasets():
        if dataset_scope == "all" or dataset.get("dataset_id") == dataset_scope:
            available.extend(str(value) for value in dataset.get("competitions", []) if str(value).strip())
    candidates = resolve_competition_candidates(question, sorted(set(available)), dataset_scope=dataset_scope)
    return candidates[0] if len(candidates) == 1 else None


def deterministic_sql(question: str, dataset_scope: str = "all") -> str | None:
    """Return safe, tested templates for common cricket metrics; otherwise use the LLM."""
    q = question.lower().strip()
    if is_standard_overs_question(question):
        return None
    comp = _actual_competition(question, dataset_scope)
    comp_filter = f" AND competition ILIKE '%{comp.replace(chr(39), chr(39) * 2)}%'" if comp else ""

    # Resolve a player's team association from match appearances, not model memory.
    player_team_match = re.search(
        r"\bwhich team(?:s)? (?:does|did) (?P<player>.+?) "
        r"(?:play for|play from|belong(?: to)?|represent)"
        r"(?:\s+(?:in|for)\s+(?:the\s+)?[A-Za-z0-9][A-Za-z0-9 &\-\']*)?\??$",
        question.strip(), flags=re.IGNORECASE,
    ) or re.search(
        r"\bwhat team(?:s)? (?:does|did) (?P<player>.+?) "
        r"(?:play for|play from|belong(?: to)?|represent)"
        r"(?:\s+(?:in|for)\s+(?:the\s+)?[A-Za-z0-9][A-Za-z0-9 &\-\']*)?\??$",
        question.strip(), flags=re.IGNORECASE,
    )
    if player_team_match:
        player = player_team_match.group("player").strip(" ?.'\"")
        player = player.replace("'", "''")
        player_filter = f"ILIKE '%{player}%'"
        return (
            "WITH player_teams AS ("
            "SELECT match_id, match_date, batting_team AS team FROM deliveries "
            f"WHERE batter {player_filter} {comp_filter} "
            "UNION ALL "
            "SELECT match_id, match_date, bowling_team AS team FROM deliveries "
            f"WHERE bowler {player_filter} {comp_filter}"
            ") SELECT team, COUNT(DISTINCT match_id) AS matches_played, "
            "MAX(CAST(match_date AS VARCHAR)) AS last_seen FROM player_teams "
            "WHERE team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> '' "
            "GROUP BY team ORDER BY last_seen DESC, matches_played DESC LIMIT 10"
        )


    # Team names/counts must cover both sides of every match. Counting only team1
    # misses teams that appear exclusively as team2 in a selected competition.
    asks_team_list = bool(
        re.search(r"\b(list|show|name|names|give me|tell me)\b.*\b(teams?|franchises?)\b", q)
        or re.search(r"\b(all|every)\b.*\b(teams?|franchises?)\b", q)
        or re.search(r"\b(what are|which are|who are)\b.*\b(teams?|franchises?)\b", q)
        or re.search(r"\bwhich teams?\b.*\b(in|from|play|compete)\b", q)
    )
    asks_team_count = bool(
        re.search(r"\b(how many|count|number of|total)\b.*\b(teams?|franchises?)\b", q)
        or re.search(r"\b(count|number)\s+of\s+(?:distinct\s+)?teams?\b", q)
    )
    team_union = (
        "SELECT team1 AS team, competition FROM matches "
        "UNION ALL SELECT team2 AS team, competition FROM matches"
    )
    if asks_team_list:
        return (
            "SELECT DISTINCT team FROM (" + team_union + ") AS team_rows "
            "WHERE team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> ''"
            f"{comp_filter} ORDER BY team"
        )
    if asks_team_count:
        return (
            "SELECT COUNT(DISTINCT team) AS team_count FROM (" + team_union + ") AS team_rows "
            "WHERE team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> ''"
            f"{comp_filter}"
        )

    # Follow-up questions about "which tournaments" refer to the set of matches,
    # not a general-knowledge question. Group at match level to avoid delivery fan-out.
    if re.search(r"\b(tournaments?|competitions?)\b", q) and re.search(
        r"\b(which|what|list|show|all|represented|belong|from)\b", q
    ):
        return (
            "SELECT competition, COUNT(*) AS match_count FROM matches "
            "WHERE competition IS NOT NULL AND TRIM(CAST(competition AS VARCHAR)) <> '' "
            "GROUP BY competition ORDER BY match_count DESC, competition ASC"
        )

    # Specific team-win counts must precede the generic match-count pattern.
    team_count = re.search(
        r"how many matches (?:has|have|did) (?P<team>.+?) (?:won|win)(?: in .+)?\??$", q
    )
    if team_count:
        team = team_count.group("team").strip(" ?.'\"")
        team = team.replace("'", "''")
        return (
            "SELECT winner AS team, COUNT(*) AS wins FROM matches "
            f"WHERE winner IS NOT NULL AND winner ILIKE '%{team}%' "
            f"{comp_filter} GROUP BY winner ORDER BY wins DESC LIMIT 1"
        )

    if re.search(
        r"\b(which|what) team\b.*\b(won|wins)\b|\bmost wins\b|\bmost matches\b.*\bwon\b",
        q,
    ):
        return (
            "SELECT winner AS team, COUNT(*) AS wins FROM matches "
            "WHERE winner IS NOT NULL "
            f"{comp_filter} GROUP BY winner ORDER BY wins DESC LIMIT 1"
        )

    # Explicit 'second' follow-ups are answerable without another model-generated query.
    if re.search(r"\b(second|runner[- ]up)\b", q) and re.search(r"\b(run|batter|batsman|scorer)\b", q):
        return (
            "SELECT batter, SUM(batter_runs) AS player_runs FROM deliveries "
            f"WHERE batter IS NOT NULL {comp_filter} "
            "GROUP BY batter ORDER BY player_runs DESC LIMIT 1 OFFSET 1"
        )

    if re.search(r"\b(how many|count|number of)\b.*\b(matches|games)\b|\btotal matches\b", q):
        format_filter = ""
        if re.search(r"\b(t20i|t20|twenty[- ]20)\b", q):
            format_filter = " AND UPPER(match_type) LIKE 'T20%'"
        elif re.search(r"\b(odi|one[- ]day)\b", q):
            format_filter = " AND UPPER(match_type) = 'ODI'"
        elif re.search(r"\btest(?: cricket| matches?)?\b", q):
            format_filter = " AND UPPER(match_type) = 'TEST'"
        return (
            "SELECT COUNT(*) AS total_matches FROM matches "
            f"WHERE 1=1{comp_filter}{format_filter}"
        )

    if re.search(
        r"\b(who|which player)\b.*\b(scored|score)\b.*\b(most|highest|maximum)\b|\bmost runs\b",
        q,
    ):
        return (
            "SELECT batter, SUM(batter_runs) AS player_runs FROM deliveries "
            f"WHERE batter IS NOT NULL {comp_filter} "
            "GROUP BY batter ORDER BY player_runs DESC LIMIT 1"
        )

    if re.search(
        r"\b(top|compare)\b.*\b(five|5)\b.*\b(run scorers|batters|batsmen)\b|\btop five run scorers\b",
        q,
    ):
        return (
            "SELECT batter, SUM(batter_runs) AS player_runs, "
            "SUM(balls_faced) AS balls_faced, "
            "ROUND(100.0 * SUM(batter_runs) / NULLIF(SUM(balls_faced), 0), 2) AS strike_rate "
            "FROM deliveries WHERE batter IS NOT NULL "
            f"{comp_filter} GROUP BY batter ORDER BY player_runs DESC LIMIT 5"
        )

    if re.search(
        r"\b(which|who)\b.*\bbowler\b.*\b(most|highest|top)\b.*\bwickets\b|\bmost wickets\b",
        q,
    ):
        return (
            "SELECT bowler, SUM(bowler_wickets) AS wickets FROM deliveries "
            f"WHERE bowler IS NOT NULL {comp_filter} "
            "GROUP BY bowler ORDER BY wickets DESC LIMIT 10"
        )

    if re.search(r"\b(how many|count)\b.*\b(run[- ]outs?|no[- ]balls?|wides?)\b", q):
        if re.search(r"run[- ]outs?", q):
            metric = "run_outs"
            predicate = "LOWER(COALESCE(wicket_kind, '')) = 'run out'"
            source = "deliveries"
        elif re.search(r"no[- ]balls?", q):
            metric = "no_balls"
            predicate = "is_no_ball = TRUE"
            source = "deliveries"
        else:
            metric = "wides"
            predicate = "is_wide = TRUE"
            source = "deliveries"
        return (
            f"SELECT COUNT(*) AS {metric} FROM {source} WHERE {predicate}"
            f"{comp_filter}"
        )

    return None


def generate_sql(
    question: str,
    history: list[dict[str, Any]] | None = None,
    dataset_scope: str = "all",
    error_feedback: str | None = None,
    query_plan: dict[str, Any] | None = None,
) -> str:
    is_tool_plan = bool(query_plan and query_plan.get("execution_mode") == "llm_tool_planner")
    if query_plan is not None:
        from backend.query.compiler import compile_query_plan
        compiled = compile_query_plan(query_plan)
        if compiled:
            logger.info(
                "SQL_PLAN_COMPILED operation=%s metric=%s entity=%s competition=%s",
                query_plan.get("operation"), query_plan.get("metric"),
                query_plan.get("entity"), query_plan.get("competition"),
            )
            return compiled
        # A structured plan is authoritative. Do not silently replace an
        # unsupported operation with an unrelated legacy regex template.
        if query_plan.get("operation") != "custom_sql" and not is_tool_plan:
            raise ValueError(
                "The structured query plan could not be compiled: "
                f"operation={query_plan.get('operation')!r}, metric={query_plan.get('metric')!r}. "
                "The query needs clarification or a supported compiler operation."
            )

    # Retain legacy deterministic templates only for external callers that have
    # not supplied a structured plan. The main chat graph always supplies one.
    if query_plan is None:
        template = deterministic_sql(question, dataset_scope)
        if template:
            logger.info("SQL_LEGACY_TEMPLATE_SELECTED question=%r", question[:180])
            return template

    schema, _allowed_tables = schema_context(dataset_scope)
    uploaded_tables = db.list_tables("cricket")
    if uploaded_tables:
        schema += "\nAdditional user-uploaded tables:\n" + "\n".join(
            f"{table['table_name']}: {table['schema'].get('columns', [])}; "
            f"description={table['schema'].get('description', '')}"
            for table in uploaded_tables
        )

    history_text = "\n".join(
        f"{item.get('role', 'user')}: {str(item.get('content', ''))[:500]}"
        for item in (history or [])[-8:]
    )
    prompt = f"""Generate exactly one read-only DuckDB SELECT query for the latest question.
Use only the schema below. Never guess aliases or columns. Use actual competition values.
Resolve every named competition against the imported competition catalogue in the
structured plan. Use the canonical stored competition value and preserve its exact scope.
Never reuse a team-alias mapping from a different competition. Follow metric definitions exactly.
Read exactly one physical table per query. Never use JOIN, EXISTS, IN (SELECT ...), or a
cross-table subquery. If the request needs multiple source tables, split it into independent
queries that return dataset_id and match_id for orchestration-level combination.
Team wins MUST group matches by matches.winner, not by competition.
If query_plan.filters.matchup_teams contains two team fragments, treat them as an explicit
head-to-head result lookup: query matches, select team1, team2 and winner, apply partial
ILIKE filters for both fragments in both team orders, and return match rows. Never aggregate
or GROUP BY winner for that request.
Batter career/season runs MUST use SUM(batter_runs) and include wicket deliveries.
Never filter WHERE is_wicket = FALSE when calculating batter runs.
For balls faced use SUM(balls_faced), not COUNT(*). For wickets use SUM(bowler_wickets).
A question asking standard overs in T20/ODI is a playing-conditions fact, not an SQL query.
Never generate SQL to answer greetings, capability questions or standard format-rule questions.
When query_plan.requires_match_keys is true, project dataset_id and match_id in every SELECT;
for aggregate queries, include both columns in GROUP BY so the result can be safely merged.

{CRICKET_SEMANTICS}

For an LLM tool-planner repair, treat the supplied planner SQL and error as the exact failed
attempt. Repair that query against the live schema. If the structured plan contains a resolved
player_person_id, filter using the role-appropriate stable ID column (batter_person_id for runs,
bowler_person_id for wickets). Never weaken that filter into a display-name OR condition. Use the
resolved source label only when no stable ID is available.

{GENERIC_ANALYTICS_GUIDANCE}

DATA SCOPE: {dataset_scope}
STRUCTURED QUERY PLAN (authoritative intent and filters):
{json.dumps(query_plan or {}, ensure_ascii=False, default=str)}
SCHEMA AND DATA CATALOG:
{schema}

RECENT CONVERSATION:
{history_text or '(none)'}

LATEST QUESTION:
{question}

{('PREVIOUS SQL ERROR: ' + error_feedback) if error_feedback else ''}

Return SQL only: no Markdown fences, commentary, multiple statements, DDL/DML,
ATTACH/COPY/PRAGMA, filesystem or network functions."""

    raw = chat(
        [
            {"role": "system", "content": "You generate safe, schema-grounded cricket analytics SQL."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        think=False,
    )
    return _clean_sql(raw)


def validate_sql(sql: str, question: str | None = None, query_plan: dict[str, Any] | None = None) -> str:
    if question and is_standard_overs_question(question):
        raise ValueError("Standard overs per side are format rules, not a delivery-table SQL metric.")

    statements = sqlglot.parse(sql, read="duckdb")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Only one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise ValueError("Only read-only SELECT statements are allowed.")

    # Analytics SQL stays single-source. A model must not introduce joins or
    # cross-table subqueries that multiply rows or blur match-level and
    # delivery-level metrics. When a request spans both sources, orchestration
    # runs separate validated queries and combines evidence by stable keys.
    if any(True for _ in tree.find_all(exp.Join)):
        raise ValueError(
            "SQL JOIN is not allowed; separate queries and keyed orchestration are required. "
            "COUNT(DISTINCT match_id) only avoids row multiplication; it does not authorize the join."
        )
    if query_plan and query_plan.get("execution_mode") == "llm_tool_planner":
        if any(True for _ in tree.find_all(exp.Exists)):
            raise ValueError("Planner SQL may not use EXISTS subqueries; split source queries for orchestration.")
        if re.search(r"\bIN\s*\(\s*SELECT\b", sql, re.I):
            raise ValueError("Planner SQL may not use IN subqueries; split source queries for orchestration.")

    # DuckDB rejects aggregates in GROUP BY. Catch this before execution so a
    # repaired planner request gets a precise, portable error rather than a raw
    # database exception.
    for group in tree.find_all(exp.Group):
        if any(isinstance(node, exp.AggFunc) for node in group.walk()):
            raise ValueError("GROUP BY cannot contain an aggregate expression.")
        _reject_aggregate_group_ordinals(group)

    for function in tree.find_all(exp.Func):
        function_name = (
            function.name.lower()
            if isinstance(function, exp.Anonymous)
            else function.sql_name().lower()
        )
        if function_name in BLOCKED_FUNCTIONS:
            raise ValueError(f"Blocked SQL function: {function_name}")

    _schema, allowed = schema_context("all")
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    physical_tables: set[str] = set()
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Table functions are not allowed.")
        if table.catalog or table.db:
            raise ValueError("External or qualified database references are not allowed.")
        name = table.name.lower()
        if name not in allowed and name not in cte_names:
            raise ValueError(f"Unregistered table: {table.name}")
        if name not in cte_names:
            physical_tables.add(name)
    if len(physical_tables) > 1:
        raise ValueError("A query may read only one registered source table; split cross-table work into separate queries.")

    # These lexical checks protect legacy template/fallback routes.  The tool
    # planner already supplies an explicit SQL action and must be judged by the
    # schema, AST and execution result instead of being forced into an unrelated
    # question-shaped template (for example, a head-to-head match as team wins).
    is_tool_plan = bool(query_plan and query_plan.get("execution_mode") == "llm_tool_planner")
    if question and not is_tool_plan:
        lowered_question = question.lower()
        normalized_sql = re.sub(r"\s+", " ", sql.lower())
        referenced_columns = {column.name.lower() for column in tree.find_all(exp.Column)}
        group_columns = set()
        group_clause = tree.args.get("group")
        if group_clause is not None:
            group_columns = {column.name.lower() for column in group_clause.find_all(exp.Column)}

        asks_team_wins = bool(
            re.search(r"\b(which|what) team\b.*\b(won|wins)\b", lowered_question)
            or re.search(r"\bmost (?:matches )?won\b|\bmost wins\b", lowered_question)
        )
        # A latest-match lookup may naturally ask who won, but must select one
        # dated match rather than aggregate a leaderboard by winner.
        asks_latest_match = bool(re.search(r"\b(last|latest|most recent)\s+match\b", lowered_question))
        if asks_team_wins and not asks_latest_match:
            if "winner" not in referenced_columns or "winner" not in group_columns:
                raise ValueError(
                    "Team-win questions must group match rows by the matches.winner column."
                )

        asks_batter_runs = bool(
            re.search(r"\b(most|highest|top)\b.*\bruns\b|\btop five run scorers\b", lowered_question)
        )
        if asks_batter_runs and "deliveries" in physical_tables:
            if "batter_runs" not in normalized_sql or "sum" not in normalized_sql:
                raise ValueError("Batter-run questions must aggregate SUM(batter_runs).")
            if (
                re.search(r"where [^;]*is_wicket\s*=\s*(?:false|0)", normalized_sql)
                or re.search(r"where [^;]*\bnot\s+is_wicket\b", normalized_sql)
            ):
                raise ValueError("Do not exclude wicket deliveries when calculating batter runs.")
            if "sum(total_runs)" in normalized_sql:
                raise ValueError("Do not use total_runs as an individual batter's runs.")

        asks_strike_rate = "strike rate" in lowered_question or "strike_rate" in lowered_question
        if asks_strike_rate and re.search(r"count\s*\(\s*\*\s*\)\s+as\s+balls_faced", normalized_sql):
            raise ValueError("Balls faced must use SUM(balls_faced), not COUNT(*).")

        asks_match_count = bool(re.search(r"\b(how many|count|number of|total)\b.*\b(matches|games)\b", lowered_question))
        joins_deliveries = "deliveries" in referenced_columns or "deliveries" in normalized_sql
        if asks_match_count and joins_deliveries and "count(distinct" not in normalized_sql:
            raise ValueError(
                "A match count joined to deliveries must use COUNT(DISTINCT match_id) to avoid row multiplication."
            )

    if question and is_tool_plan:
        _validate_tool_metric_semantics(tree, question, query_plan or {})

    if query_plan and query_plan.get("requires_match_keys"):
        _validate_match_key_result_shape(tree)

    if query_plan:
        _validate_plan_semantics(sql, query_plan)

    if tree.args.get("limit") is None:
        tree = tree.limit(settings.sql_max_rows)
    return tree.sql(dialect="duckdb")


def _validate_tool_metric_semantics(
    tree: exp.Expression, question: str, plan: dict[str, Any],
) -> None:
    """Reject planner SQL whose metric shape contradicts explicit user intent.

    This is deliberately about field roles (batter/bowler/match), not named
    questions, competitions, or players. It keeps an otherwise flexible tool
    planner from returning plausible-looking but wrong cricket aggregates.
    """
    intent = re.sub(r"\s+", " ", question.casefold())
    normalized = re.sub(r"\s+", " ", tree.sql(dialect="duckdb").casefold())
    sources = {
        table.name.casefold() for table in tree.find_all(exp.Table) if table.name
    }
    uses_deliveries = "deliveries" in sources
    columns = {column.name.casefold() for column in tree.find_all(exp.Column)}
    aggregates = list(tree.find_all(exp.AggFunc))
    wants_wickets = uses_deliveries and "wicket" in intent and bool(
        re.search(r"\b(how many|count|number|total|most|highest|top|taken|took)\b", intent)
    )
    wants_runs = uses_deliveries and "run" in intent and "wicket" not in intent and not re.search(r"\brun[- ]outs?\b", intent) and bool(
        re.search(r"\b(how many|count|number|total|most|highest|top|scored|score|scorer)\b", intent)
    )
    wants_economy_rate = uses_deliveries and bool(re.search(r"\beconomy(?:\s+rate)?\b", intent))
    wants_match_count = bool(re.search(r"\b(how many|count|number of|total)\b.*\b(matches|games)\b", intent))
    ranking = bool(re.search(r"\b(most|highest|top|leading)\b", intent))

    if wants_wickets:
        has_bowler_wicket_sum = any(
            aggregate.sql_name().casefold() == "sum"
            and any(column.name.casefold() == "bowler_wickets" for column in aggregate.find_all(exp.Column))
            for aggregate in aggregates
        )
        if not has_bowler_wicket_sum:
            raise ValueError("Wicket analysis must aggregate SUM(bowler_wickets).")
        if ranking and ("bowler" not in normalized or not re.search(r"group by[^;]*\bbowler\b", normalized)):
            raise ValueError("Wicket rankings must identify and group by bowler.")
    if wants_runs:
        has_batter_run_sum = any(
            aggregate.sql_name().casefold() == "sum"
            and any(column.name.casefold() == "batter_runs" for column in aggregate.find_all(exp.Column))
            for aggregate in aggregates
        )
        if not has_batter_run_sum:
            raise ValueError("Batting-run analysis must aggregate SUM(batter_runs).")
        if ranking and ("batter" not in normalized or not re.search(r"group by[^;]*\bbatter\b", normalized)):
            raise ValueError("Run rankings must identify and group by batter.")
    if wants_economy_rate:
        has_bowler_runs_sum = any(
            aggregate.sql_name().casefold() == "sum"
            and any(column.name.casefold() == "bowler_runs_conceded" for column in aggregate.find_all(exp.Column))
            for aggregate in aggregates
        )
        uses_legal_delivery_count = bool(
            re.search(
                r"count\s*\(\s*\*\s*\)\s*filter\s*\(\s*where\s+(?:[a-z_][\w]*\.)?is_legal_delivery\b",
                normalized,
            )
            or re.search(
                r"sum\s*\(\s*case\s+when\s+(?:[a-z_][\w]*\.)?is_legal_delivery\b",
                normalized,
            )
        )
        if not has_bowler_runs_sum or not uses_legal_delivery_count:
            raise ValueError(
                "Bowling economy rate must use SUM(bowler_runs_conceded) per legal delivery, scaled to six balls."
            )
        if not re.search(r"\b6(?:\.0+)?\s*\*", normalized):
            raise ValueError("Bowling economy rate must convert legal deliveries to six-ball overs.")
        if "batter_runs" in columns or "balls_faced" in columns:
            raise ValueError("Bowling economy rate cannot use batting runs or balls faced.")
    if wants_match_count and "deliveries" in normalized and "count(distinct" not in normalized:
        raise ValueError("Match counts using delivery rows must use COUNT(DISTINCT match_id).")

    # A scalar request such as a career total must not be silently converted to
    # per-match/per-season rows just to satisfy an incidental GROUP BY emitted
    # by the model. Breakdowns are permitted when the user asks for that grain.
    if aggregates and not _requests_grouped_breakdown(intent):
        grouped_dimensions = _grouped_column_names(tree)
        if plan.get("requires_match_keys"):
            # Bundle keys establish the requested per-match grain. They are
            # orchestration metadata and do not count as an unrequested user
            # breakdown; the statistic's entity is still validated below.
            grouped_dimensions -= {"dataset_id", "match_id"}
        if ranking:
            ranked_column = "bowler" if wants_wickets else "batter" if wants_runs else None
            allowed = {ranked_column} if ranked_column else set()
            unexpected = grouped_dimensions - allowed
        else:
            unexpected = grouped_dimensions
        if unexpected:
            rendered = ", ".join(sorted(unexpected))
            raise ValueError(
                "Planner SQL groups the result by unrequested dimensions: "
                f"{rendered}. Remove unrequested grouping dimensions."
            )

    entity = str(plan.get("entity") or "").strip()
    filters = plan.get("filters") or {}
    person_id = filters.get("player_person_id")
    if plan.get("entity_type") == "player" and (entity or person_id):
        if person_id:
            player_columns = (
                ["bowler_person_id"] if wants_wickets else
                ["bowler_person_id"] if wants_economy_rate else
                ["batter_person_id"] if wants_runs else
                ["batter_person_id", "bowler_person_id"]
            )
            if not any(_has_identity_guarantee(tree, column, str(person_id)) for column in player_columns):
                raise ValueError("Planner SQL omitted the resolved stable player identity filter.")
        else:
            if normalize_sql_name(entity) not in normalize_sql_name(normalized):
                raise ValueError("Planner SQL omitted the resolved player scorecard label.")
            player_column = "bowler" if wants_wickets or wants_economy_rate else "batter" if wants_runs else None
            if player_column and player_column not in columns:
                raise ValueError(f"Player analysis must filter on deliveries.{player_column}.")


def _has_identity_literal(tree: exp.Expression, column_name: str, person_id: str) -> bool:
    """Check an equality predicate binds the requested sourced identity ID."""
    expected = str(person_id).casefold()
    for comparison in tree.find_all(exp.EQ):
        left, right = comparison.this, comparison.expression
        for column, literal in ((left, right), (right, left)):
            if isinstance(column, exp.Column) and column.name.casefold() == column_name.casefold():
                if isinstance(literal, exp.Literal) and str(literal.this).casefold() == expected:
                    return True
    return False


def _has_identity_guarantee(tree: exp.Expression, column_name: str, person_id: str) -> bool:
    """Require the sourced ID on every boolean path to a deliveries scan.

    A textual equality anywhere in the SQL is insufficient: ``label = 'X' OR
    person_id = 'id' AND dataset_id = ...`` admits every label match because AND
    binds more tightly than OR. Here OR requires both branches to guarantee the
    ID, while an ID predicate in either side of AND is sufficient.
    """
    scans = []
    for select in tree.find_all(exp.Select):
        from_clause = select.args.get("from_")
        source = from_clause.this if from_clause is not None else None
        if isinstance(source, exp.Table) and source.name.casefold() == "deliveries":
            scans.append(select)
    if not scans:
        return False
    return all(
        select.args.get("where") is not None
        and _predicate_guarantees_identity(
            select.args["where"].this, column_name, person_id,
        )
        for select in scans
    )


def _predicate_guarantees_identity(
    predicate: exp.Expression, column_name: str | tuple[str, ...], person_id: str,
) -> bool:
    if isinstance(predicate, exp.Paren):
        return _predicate_guarantees_identity(predicate.this, column_name, person_id)
    if isinstance(predicate, exp.And):
        return (
            _predicate_guarantees_identity(predicate.this, column_name, person_id)
            or _predicate_guarantees_identity(predicate.expression, column_name, person_id)
        )
    if isinstance(predicate, exp.Or):
        return (
            _predicate_guarantees_identity(predicate.this, column_name, person_id)
            and _predicate_guarantees_identity(predicate.expression, column_name, person_id)
        )
    if not isinstance(predicate, exp.EQ):
        return False
    expected = str(person_id).casefold()
    accepted_columns = (
        {column_name.casefold()} if isinstance(column_name, str)
        else {name.casefold() for name in column_name}
    )
    for column, literal in ((predicate.this, predicate.expression), (predicate.expression, predicate.this)):
        if (
            isinstance(column, exp.Column)
            and column.name.casefold() in accepted_columns
            and isinstance(literal, exp.Literal)
            and str(literal.this).casefold() == expected
        ):
            return True
    return False


def _enforce_resolved_player_identity(
    sql: str, question: str, plan: dict[str, Any],
) -> str:
    """Add the sourced player ID as a mandatory predicate on delivery scans.

    Model-generated filters are suggestions. The resolved identity in the
    orchestration plan is authoritative, so AND it onto every delivery scan
    before validating/executing the SQL. This also makes a label OR branch safe.
    """
    person_id = (plan.get("filters") or {}).get("player_person_id")
    if (
        plan.get("execution_mode") != "llm_tool_planner"
        or plan.get("entity_type") != "player"
        or not person_id
    ):
        return sql

    intent = question.casefold()
    if "wicket" in intent or re.search(r"\beconomy(?:\s+rate)?\b", intent):
        identity_columns = ("bowler_person_id",)
    elif re.search(r"\b(run|runs|score|scored|scorer|strike rate|boundary|boundaries|four|fours|six|sixes)\b", intent):
        identity_columns = ("batter_person_id",)
    else:
        identity_columns = ("batter_person_id", "bowler_person_id")

    tree = sqlglot.parse_one(sql, read="duckdb")
    changed = False
    for select in tree.find_all(exp.Select):
        from_clause = select.args.get("from_")
        source = from_clause.this if from_clause is not None else None
        if not isinstance(source, exp.Table) or source.name.casefold() != "deliveries":
            continue
        where = select.args.get("where")
        if where is not None and _predicate_guarantees_identity(
            where.this, identity_columns, str(person_id),
        ):
            continue

        table_alias = source.alias_or_name
        predicates = [
            exp.EQ(
                this=exp.column(column, table=table_alias),
                expression=exp.Literal.string(str(person_id)),
            )
            for column in identity_columns
        ]
        identity_predicate = predicates[0]
        for predicate in predicates[1:]:
            identity_predicate = exp.Paren(
                this=exp.Or(this=identity_predicate, expression=predicate),
            )
        if where is None:
            select.set("where", exp.Where(this=identity_predicate))
        else:
            select.set("where", exp.Where(
                this=exp.And(
                    this=exp.Paren(this=where.this.copy()),
                    expression=identity_predicate,
                ),
            ))
        changed = True

    if changed:
        logger.info("SQL_RESOLVED_PLAYER_ID_ENFORCED person_id=%s", person_id)
        return tree.sql(dialect="duckdb")
    return sql


def _requests_grouped_breakdown(question: str) -> bool:
    return bool(re.search(
        r"\b(?:by|per|each|every|across)\s+(?:the\s+)?"
        r"(?:dataset|competition|tournament|season|year|match|game|format|stage|innings|team|bowler|batter)\b"
        r"|\b(?:breakdown|trend|over time)\b",
        question,
    ))


def _grouped_column_names(tree: exp.Expression) -> set[str]:
    columns: set[str] = set()
    for group in tree.find_all(exp.Group):
        select = group.parent if isinstance(group.parent, exp.Select) else None
        for grouped in group.expressions:
            if isinstance(grouped, exp.Literal) and not grouped.is_string and str(grouped.this).isdigit():
                position = int(grouped.this) - 1
                if select is None or not 0 <= position < len(select.expressions):
                    columns.add("__invalid_group_ordinal__")
                    continue
                projection = select.expressions[position]
                projection = projection.this if isinstance(projection, exp.Alias) else projection
                projected_columns = [column.name.casefold() for column in projection.find_all(exp.Column)]
                columns.update(projected_columns or {"__aggregate_projection__"})
            else:
                columns.update(column.name.casefold() for column in grouped.find_all(exp.Column))
    return columns


def _reject_aggregate_group_ordinals(group: exp.Group) -> None:
    """Catch positional GROUP BY references that resolve to aggregate SELECTs."""
    select = group.parent if isinstance(group.parent, exp.Select) else None
    if select is None:
        return
    for grouped in group.expressions:
        if not isinstance(grouped, exp.Literal) or grouped.is_string or not str(grouped.this).isdigit():
            continue
        position = int(grouped.this) - 1
        if 0 <= position < len(select.expressions):
            if any(True for _ in select.expressions[position].find_all(exp.AggFunc)):
                raise ValueError("GROUP BY ordinal cannot refer to an aggregate SELECT expression.")


def _remove_aggregate_group_ordinals(sql: str, plan: dict[str, Any]) -> str:
    """Remove invalid positional grouping of aggregate projections before execution."""
    if plan.get("execution_mode") != "llm_tool_planner":
        return sql
    tree = sqlglot.parse_one(sql, read="duckdb")
    changed = False
    for select in tree.find_all(exp.Select):
        group = select.args.get("group")
        if group is None:
            continue
        remaining: list[exp.Expression] = []
        removed = False
        for grouped in group.expressions:
            if isinstance(grouped, exp.Literal) and not grouped.is_string and str(grouped.this).isdigit():
                position = int(grouped.this) - 1
                if 0 <= position < len(select.expressions):
                    projection = select.expressions[position]
                    if any(True for _ in projection.find_all(exp.AggFunc)):
                        removed = True
                        continue
            remaining.append(grouped)
        if removed:
            if remaining:
                group.set("expressions", remaining)
            else:
                select.set("group", None)
            changed = True
    if changed:
        logger.info("SQL_AGGREGATE_GROUP_ORDINAL_REMOVED")
        return tree.sql(dialect="duckdb")
    return sql


def _validate_match_key_result_shape(tree: exp.Expression) -> None:
    """Require bundle queries to project stable keys at the requested grain."""
    selects = _result_selects(tree)
    if not selects:
        raise ValueError("A keyed bundle query must be a SELECT statement.")
    for select in selects:
        projected: set[str] = set()
        for projection in select.expressions:
            column = projection.this if isinstance(projection, exp.Alias) else projection
            alias = projection.alias_or_name.casefold()
            if isinstance(column, exp.Column) and column.name.casefold() == alias:
                projected.add(alias)
        missing = {"dataset_id", "match_id"} - projected
        if missing:
            raise ValueError(
                "A keyed bundle query must select dataset_id and match_id; "
                f"missing {', '.join(sorted(missing))}."
            )
        if any(True for _ in select.find_all(exp.AggFunc)):
            group = select.args.get("group")
            grouped = {
                column.name.casefold()
                for column in (group.find_all(exp.Column) if group is not None else [])
            }
            if not {"dataset_id", "match_id"}.issubset(grouped):
                raise ValueError("An aggregate keyed bundle query must group by dataset_id and match_id.")


def _result_selects(tree: exp.Expression) -> list[exp.Select]:
    """Return output SELECTs while leaving helper CTE projections unconstrained."""
    if isinstance(tree, exp.Select):
        return [tree]
    if isinstance(tree, (exp.Union, exp.Intersect, exp.Except)):
        return _result_selects(tree.this) + _result_selects(tree.expression)
    if isinstance(tree, (exp.Subquery, exp.Paren)):
        return _result_selects(tree.this)
    return []


def sql_projects_match_keys(sql: str) -> bool:
    """Return whether each result SELECT explicitly projects both stable match keys."""
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        # Let the normal SQL validation/repair loop handle malformed planner SQL.
        return False
    selects = _result_selects(tree)
    if not selects:
        return False
    for select in selects:
        projected: set[str] = set()
        for projection in select.expressions:
            column = projection.this if isinstance(projection, exp.Alias) else projection
            alias = projection.alias_or_name.casefold()
            if isinstance(column, exp.Column) and column.name.casefold() == alias:
                projected.add(alias)
        if not {"dataset_id", "match_id"}.issubset(projected):
            return False
    return True


def _validate_tool_result_shape(
    sql: str, question: str, plan: dict[str, Any], rows: list[dict[str, Any]],
) -> None:
    filters = plan.get("filters") or {}
    matchup_teams = filters.get("matchup_teams") or []
    if isinstance(matchup_teams, list) and len(matchup_teams) == 2:
        first, second = (normalize_sql_name(str(team)) for team in matchup_teams)
        for row in rows:
            if row.get("team1") is not None and row.get("team2") is not None:
                first_side = normalize_sql_name(str(row.get("team1") or ""))
                second_side = normalize_sql_name(str(row.get("team2") or ""))
            elif row.get("batting_team") is not None and row.get("bowling_team") is not None:
                first_side = normalize_sql_name(str(row.get("batting_team") or ""))
                second_side = normalize_sql_name(str(row.get("bowling_team") or ""))
            else:
                continue
            direct = first in first_side and second in second_side
            reversed_pair = second in first_side and first in second_side
            if not (direct or reversed_pair):
                raise ValueError("A head-to-head query returned a row outside the requested team pairing.")
    match_date = filters.get("match_date")
    if match_date:
        for row in rows:
            if row.get("match_date") is not None and str(row.get("match_date"))[:10] != str(match_date):
                raise ValueError("A head-to-head query returned a row outside the requested match date.")

    if plan.get("execution_mode") != "llm_tool_planner":
        return
    if plan.get("requires_match_keys"):
        for row in rows:
            keys = {str(key).casefold(): value for key, value in row.items()}
            if keys.get("dataset_id") is None or keys.get("match_id") is None:
                raise ValueError("A keyed bundle query returned a missing or null dataset_id/match_id key.")
    tree = sqlglot.parse_one(sql, read="duckdb")
    has_aggregate = any(True for _ in tree.find_all(exp.AggFunc))
    intent = re.sub(r"\s+", " ", question.casefold())
    ranking = bool(re.search(r"\b(most|highest|top|leading)\b", intent))
    if (
        has_aggregate and len(rows) > 1 and not ranking
        and not _requests_grouped_breakdown(intent)
    ):
        raise ValueError(
            "The aggregate returned multiple rows for a scalar question; "
            "remove unrequested grouping or union branches."
        )


def _aggregate_result_is_empty(sql: str, rows: list[dict[str, Any]]) -> bool:
    """Identify NULL-only aggregate output, which is not answer evidence."""
    if not rows:
        return False
    tree = sqlglot.parse_one(sql, read="duckdb")
    aggregates = list(tree.find_all(exp.AggFunc))
    if not aggregates:
        return False
    values = [value for row in rows for value in row.values()]
    return bool(values) and all(value is None for value in values)


def _validate_plan_semantics(sql: str, plan: dict[str, Any]) -> None:
    """Reject syntactically valid SQL that contradicts the structured query plan."""
    normalized = re.sub(r"\s+", " ", sql.casefold())
    operation = plan.get("operation")
    metric = plan.get("metric")
    entity = plan.get("entity")
    competition = plan.get("competition")
    filters = plan.get("filters") or {}
    person_id = filters.get("player_person_id")
    parsed = sqlglot.parse_one(sql, read="duckdb")

    matchup_teams = filters.get("matchup_teams")
    if isinstance(matchup_teams, list) and len(matchup_teams) == 2:
        sources = {
            table.name.casefold()
            for table in parsed.find_all(exp.Table)
            if table.name
        }
        selected = {
            str(expression.alias_or_name).casefold()
            for expression in parsed.expressions
        }
        selects_all_columns = any(True for _ in parsed.find_all(exp.Star))
        where = parsed.args.get("where")
        where_sql = where.sql(dialect="duckdb").casefold() if where is not None else ""
        where_normalized = normalize_sql_name(where_sql)
        if sources == {"matches"}:
            if parsed.args.get("group") is not None or any(parsed.find_all(exp.AggFunc)):
                raise ValueError("A head-to-head result must return matching fixture rows, not an aggregate win ranking.")
            if not selects_all_columns and not {"team1", "team2", "winner"}.issubset(selected):
                raise ValueError("A head-to-head result must return both recorded teams and the match winner.")
            team_columns = ("team1", "team2")
        elif sources == {"deliveries"}:
            # A companion statistic query may use the same fixture constraint
            # against denormalized delivery teams. Its results are tied back to
            # the match-level query through dataset_id + match_id.
            team_columns = ("batting_team", "bowling_team")
        else:
            raise ValueError("A matchup query must use either the matches or deliveries source alone.")
        if not all(column in where_sql for column in team_columns) or " or " not in where_sql:
            raise ValueError("A matchup filter must constrain both teams and allow either team order.")
        for team in matchup_teams:
            fragment = normalize_sql_name(str(team))
            if not fragment or fragment not in where_normalized:
                raise ValueError("The SQL matchup filter omitted one of the explicitly requested teams.")

    match_date = filters.get("match_date")
    if match_date:
        where = parsed.args.get("where")
        where_normalized = normalize_sql_name(where.sql(dialect="duckdb") if where is not None else "")
        if (
            "match date" not in where_normalized
            and "match_date" not in (where.sql(dialect="duckdb").casefold() if where is not None else "")
        ) or normalize_sql_name(str(match_date)) not in where_normalized:
            raise ValueError("The SQL query must apply the explicitly requested match date in its WHERE clause.")

    if metric == "batter_runs" or operation == "player_runs":
        if "sum(batter_runs)" not in normalized:
            raise ValueError("Query plan requires batter runs aggregated with SUM(batter_runs).")
        if "sum(total_runs)" in normalized:
            raise ValueError("Individual batter runs cannot be calculated from total_runs.")
        if re.search(r"where [^;]*is_wicket\s*=\s*(?:false|0)", normalized):
            raise ValueError("Batter-run aggregation must include wicket deliveries.")
    if metric == "bowler_wickets" or operation == "player_wickets":
        if "sum(bowler_wickets)" not in normalized:
            raise ValueError("Query plan requires SUM(bowler_wickets).")
        if operation == "rank_players" and not re.search(r"group by[^;]*\bbowler\b", normalized):
            raise ValueError("Bowling rankings must group by bowler, not batter.")
    filters = plan.get("filters") or {}
    person_id = filters.get("player_person_id")
    if operation == "player_runs" and entity:
        if person_id:
            valid_player_filter = _has_identity_literal(parsed, "batter_person_id", str(person_id))
        else:
            valid_player_filter = "batter" in normalized and normalize_sql_name(entity) in normalized
        if not valid_player_filter:
            raise ValueError("Generated SQL does not apply the requested batter entity filter.")
    if operation == "player_strike_rate":
        if "sum(batter_runs)" not in normalized or "sum(balls_faced)" not in normalized:
            raise ValueError("Player strike rate must use SUM(batter_runs) and SUM(balls_faced).")
        if entity:
            valid_player_filter = (
                _has_identity_literal(parsed, "batter_person_id", str(person_id))
                if person_id else "batter" in normalized and normalize_sql_name(entity) in normalized
            )
            if not valid_player_filter:
                raise ValueError("Player strike-rate SQL does not apply the requested batter entity filter.")
    if operation == "player_wickets" and entity:
        valid_player_filter = (
            _has_identity_literal(parsed, "bowler_person_id", str(person_id))
            if person_id else "bowler" in normalized and normalize_sql_name(entity) in normalized
        )
        if not valid_player_filter:
            raise ValueError("Generated SQL does not apply the requested bowler entity filter.")
    if operation == "player_economy_rate" and entity:
        if "bowler_runs_conceded" not in normalized or "is_legal_delivery" not in normalized:
            raise ValueError("Player economy rate must use bowler runs conceded and legal deliveries.")
        valid_player_filter = (
            _has_identity_literal(parsed, "bowler_person_id", str(person_id))
            if person_id else "bowler" in normalized and normalize_sql_name(entity) in normalized
        )
        if not valid_player_filter:
            raise ValueError("Player economy SQL does not apply the requested bowler entity filter.")
    if operation == "player_matches" and entity:
        valid_player_filter = (
            _has_identity_literal(parsed, "batter_person_id", str(person_id))
            and _has_identity_literal(parsed, "bowler_person_id", str(person_id))
            if person_id else normalize_sql_name(entity) in normalized
        )
        if "count(distinct" not in normalized or not valid_player_filter:
            raise ValueError("Player match counts must count distinct match appearances for the requested player.")
        if "batter" not in normalized or "bowler" not in normalized:
            raise ValueError("Player match appearances must include batting and bowling appearances.")
    if operation == "custom_sql" and entity:
        if normalize_sql_name(str(entity)) not in normalize_sql_name(sql):
            raise ValueError("Generated analytics SQL omitted the resolved entity from the query plan.")
    if operation == "player_teams" and entity:
        required = ("batter", "bowler", "batting_team", "bowling_team")
        if any(column not in normalized for column in required):
            raise ValueError("Player-team analysis must include batting and bowling team appearances.")
        valid_player_filter = (
            _has_identity_literal(parsed, "batter_person_id", str(person_id))
            and _has_identity_literal(parsed, "bowler_person_id", str(person_id))
            if person_id else normalize_sql_name(entity) in normalized
        )
        if not valid_player_filter:
            raise ValueError("Player-team SQL does not filter for the requested player.")
    if operation in {"team_count", "team_list"}:
        if "team1" not in normalized or "team2" not in normalized:
            raise ValueError("Team name queries must inspect both teams in each match.")
    if operation == "team_wins":
        # The compiler may group a canonical CASE expression containing winner,
        # not the literal string `GROUP BY winner`.
        if "winner" not in normalized or not re.search(r"group by[^;]*\bwinner\b", normalized):
            raise ValueError("Team-win queries must group by the recorded winner.")
    if operation == "rank_players" and metric == "batter_runs":
        if "group by batter" not in normalized or "sum(batter_runs)" not in normalized:
            raise ValueError("Run-scorer rankings must group by batter and sum batter_runs.")
    if operation == "rank_players" and metric == "bowler_wickets":
        if "group by bowler" not in normalized or "sum(bowler_wickets)" not in normalized:
            raise ValueError("Wicket-taker rankings must group by bowler and sum bowler_wickets.")
    if operation == "rank_players" and metric == "strike_rate":
        if "group by batter" not in normalized or "sum(balls_faced)" not in normalized or "sum(batter_runs)" not in normalized:
            raise ValueError("Strike-rate rankings must group by batter and use SUM(balls_faced) and SUM(batter_runs).")
    if operation == "rank_players" and metric == "economy_rate":
        if "group by bowler" not in normalized or "bowler_runs_conceded" not in normalized or "is_legal_delivery" not in normalized:
            raise ValueError("Economy rankings must group by bowler and use bowler runs conceded over legal deliveries.")
        expected_direction = "asc" if str(plan.get("sort_direction", "desc")).lower() == "asc" else "desc"
        if not re.search(rf"order by[^;]*\beconomy_rate\s+{expected_direction}\b", normalized):
            raise ValueError(f"Economy-rate ranking must sort {expected_direction.upper()} by economy_rate.")
    if operation == "rank_players" and int(plan.get("limit") or 1) > 1 and int(plan.get("rank") or 1) == 1:
        expected_limit = max(1, min(int(plan.get("limit") or 1), 50))
        if not re.search(rf"\blimit\s+{expected_limit}\b", normalized):
            raise ValueError("Top-N ranking SQL does not implement the requested result limit.")
    if plan.get("format") and "match_type" not in normalized:
        raise ValueError("The requested match format is missing from the SQL filter.")
    if plan.get("season") and normalize_sql_name(str(plan["season"])) not in normalize_sql_name(sql):
        raise ValueError("The requested season is missing from the SQL filter.")
    if competition:
        if not sql_enforces_competition(sql, str(competition)):
            raise ValueError("Generated SQL omitted the explicit competition predicate from the query plan.")
    if plan.get("rank", 1) > 1 and operation == "rank_players":
        offset = int(plan["rank"]) - 1
        if not re.search(rf"\boffset\s+{offset}\b", normalized):
            raise ValueError("Generated SQL does not implement the requested ranking position.")


def normalize_sql_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def sql_enforces_competition(sql: str, competition: str) -> bool:
    """Check a competition predicate or an equivalent registered dataset filter."""
    normalized = re.sub(r"\s+", " ", sql.casefold())
    if (
        normalize_sql_name(competition) in normalize_sql_name(sql)
        and re.search(r"\bcompetition\s*(?:ilike|like|=|in\s*\()", normalized)
    ):
        return True
    for dataset in db.list_datasets():
        if not any(str(value).casefold() == competition.casefold() for value in dataset.get("competitions", [])):
            continue
        dataset_id = str(dataset.get("dataset_id") or "")
        if dataset_id and "dataset_id" in normalized and dataset_id.casefold() in normalized:
            return True
    return False


def run_nl2sql(
    question: str,
    history: list[dict[str, Any]] | None = None,
    dataset_scope: str = "all",
    request_id: str | None = None,
    query_plan: dict[str, Any] | None = None,
    sql_override: str | None = None,
) -> dict[str, Any]:
    request_id = request_id or str(uuid.uuid4())
    # A tool-planner query is intentionally executed first as authored, then
    # receives one model repair with the exact validation/database failure.
    is_tool_plan = bool(query_plan and query_plan.get("execution_mode") == "llm_tool_planner")
    attempts = 2 if (is_tool_plan or settings.sql_retry_once) else 1
    sql = sql_override or generate_sql(question, history, dataset_scope, query_plan=query_plan)
    logger.info(
        "SQL_GENERATED\nSQL:\n%s\nrequest_id=%s dataset_scope=%s",
        sql, request_id, dataset_scope,
    )

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            sql = _enforce_resolved_player_identity(sql, question, query_plan or {})
            sql = _remove_aggregate_group_ordinals(sql, query_plan or {})
            safe_sql = validate_sql(sql, question=question, query_plan=query_plan)
            logger.info("SQL_VALIDATED request_id=%s attempt=%s", request_id, attempt + 1)
            rows, elapsed = dataset_store.execute_query(safe_sql, dataset_scope)
            _validate_tool_result_shape(safe_sql, question, query_plan or {}, rows)
            if _aggregate_result_is_empty(safe_sql, rows):
                raise ValueError("The aggregate returned no matching evidence; check resolved entities and filters.")
            logger.info(
                "SQL_EXECUTED request_id=%s attempt=%s elapsed_s=%s rows=%s\nSQL:\n%s",
                request_id, attempt + 1, elapsed, len(rows), safe_sql,
            )
            logger.info("SQL_RESULT request_id=%s rows=%s", request_id, len(rows))
            return {
                "sql": safe_sql,
                "rows": rows,
                "execution_seconds": elapsed,
                "dataset_scope": dataset_scope,
                "query_plan": query_plan,
                "repair_attempts": attempt,
            }
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                logger.info(
                    "SQL_REPAIR_TRIGGERED request_id=%s attempt=%s error_type=%s error=%s",
                    request_id, attempt + 1, type(exc).__name__, str(exc),
                )
                sql = generate_sql(
                    question, history, dataset_scope,
                    error_feedback=f"{exc}\nPrevious SQL (repair it, do not repeat it): {sql}",
                    query_plan=query_plan,
                )
                logger.info("SQL_REGENERATED request_id=%s\nSQL:\n%s", request_id, sql)
            else:
                logger.exception(
                    "SQL_ATTEMPT_FAILED request_id=%s attempt=%s",
                    request_id, attempt + 1,
                )

    assert last_error is not None
    raise last_error
