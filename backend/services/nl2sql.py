"""Cricket-aware NL2SQL with metric templates, schema grounding and SQL safety."""

from __future__ import annotations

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
7. Team wins: group matches by matches.winner and COUNT(*) where winner IS NOT NULL.
8. Matches per competition: group by competition. This is NOT the same as team wins.
9. Never filter out wicket deliveries when calculating batter career/season runs.
10. Use actual competition values supplied in schema. IPL may be stored as
    'Indian Premier League'; never assume competition='IPL' exists literally.
11. Do not include or exclude Super Overs unless requested. State the scope if relevant.
12. Team lists/counts must consider BOTH matches.team1 and matches.team2.
13. A distinct team-name count is not necessarily a distinct franchise count: historical
    names/renames may appear as separate labels. Describe these as team names as recorded.
14. For player-team association, use deliveries.batting_team for batter appearances
    and deliveries.bowling_team for bowler appearances. Do not guess a current franchise.
15. Never invent columns. If required data is absent, explain the limitation.
"""



def _clean_sql(raw_sql: str) -> str:
    text = raw_sql.strip()
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^SQL\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().rstrip(";")


def _actual_competition(question: str, dataset_scope: str) -> str | None:
    """Resolve a competition alias only when the question actually names one.

    This must remain lazy: ordinary questions such as team wins or top scorers do
    not need the dataset registry, and deterministic SQL should be unit-testable
    without opening the user's persistent metadata database.
    """
    lowered = question.lower()
    mentions_ipl = bool(re.search(r"\bipl\b|indian premier league", lowered))
    mentions_sa20 = bool(re.search(r"\bsa20\b", lowered))
    if not mentions_ipl and not mentions_sa20:
        return None
    if mentions_ipl and mentions_sa20:
        return None

    available: list[str] = []
    for dataset in db.list_datasets():
        if dataset_scope == "all" or dataset["dataset_id"] == dataset_scope:
            available.extend(dataset.get("competitions", []))

    if mentions_ipl:
        for value in available:
            if "indian premier league" in value.lower() or value.lower() == "ipl":
                return value
        return None
    if mentions_sa20:
        for value in available:
            if "sa20" in value.lower():
                return value
        return None
    return None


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
        r"(?:\s+(?:in|for)\s+(?:the\s+)?(?:IPL|Indian Premier League|SA20))?\??$",
        question.strip(), flags=re.IGNORECASE,
    ) or re.search(
        r"\bwhat team(?:s)? (?:does|did) (?P<player>.+?) "
        r"(?:play for|play from|belong(?: to)?|represent)"
        r"(?:\s+(?:in|for)\s+(?:the\s+)?(?:IPL|Indian Premier League|SA20))?\??$",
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
) -> str:
    template = deterministic_sql(question, dataset_scope)
    if template:
        logger.info("SQL_TEMPLATE_SELECTED question=%r", question[:180])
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
For IPL requests, use the stored competition value (often 'Indian Premier League'), not
an assumed literal competition='IPL'. Follow the metric definitions exactly.
Team wins MUST group matches by matches.winner, not by competition.
Never join matches to deliveries merely to count matches; each delivery join multiplies match rows.
If a match-level count ever requires a delivery join, use COUNT(DISTINCT matches.match_id).
Batter career/season runs MUST use SUM(batter_runs) and include wicket deliveries.
Never filter WHERE is_wicket = FALSE when calculating batter runs.
For balls faced use SUM(balls_faced), not COUNT(*). For wickets use SUM(bowler_wickets).
A question asking standard overs in T20/ODI is a playing-conditions fact, not an SQL query.
Never generate SQL to answer greetings, capability questions or standard format-rule questions.

{CRICKET_SEMANTICS}

DATA SCOPE: {dataset_scope}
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


def validate_sql(sql: str, question: str | None = None) -> str:
    if question and is_standard_overs_question(question):
        raise ValueError("Standard overs per side are format rules, not a delivery-table SQL metric.")

    statements = sqlglot.parse(sql, read="duckdb")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Only one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise ValueError("Only read-only SELECT statements are allowed.")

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
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Table functions are not allowed.")
        if table.catalog or table.db:
            raise ValueError("External or qualified database references are not allowed.")
        name = table.name.lower()
        if name not in allowed and name not in cte_names:
            raise ValueError(f"Unregistered table: {table.name}")

    if question:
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
        if asks_team_wins:
            if "winner" not in referenced_columns or "winner" not in group_columns:
                raise ValueError(
                    "Team-win questions must group match rows by the matches.winner column."
                )

        asks_batter_runs = bool(
            re.search(r"\b(most|highest|top)\b.*\bruns\b|\btop five run scorers\b", lowered_question)
        )
        if asks_batter_runs:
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

    if tree.args.get("limit") is None:
        tree = tree.limit(settings.sql_max_rows)
    return tree.sql(dialect="duckdb")


def run_nl2sql(
    question: str,
    history: list[dict[str, Any]] | None = None,
    dataset_scope: str = "all",
    request_id: str | None = None,
) -> dict[str, Any]:
    request_id = request_id or str(uuid.uuid4())
    attempts = 2 if settings.sql_retry_once else 1
    sql = generate_sql(question, history, dataset_scope)
    logger.info(
        "SQL_GENERATED\nSQL:\n%s\nrequest_id=%s dataset_scope=%s",
        sql, request_id, dataset_scope,
    )

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            safe_sql = validate_sql(sql, question=question)
            logger.info("SQL_VALIDATED request_id=%s attempt=%s", request_id, attempt + 1)
            rows, elapsed = dataset_store.execute_query(safe_sql, dataset_scope)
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
            }
        except Exception as exc:
            last_error = exc
            logger.exception(
                "SQL_ATTEMPT_FAILED request_id=%s attempt=%s",
                request_id, attempt + 1,
            )
            if attempt + 1 < attempts:
                sql = generate_sql(
                    question, history, dataset_scope, error_feedback=str(exc)
                )
                logger.info("SQL_REGENERATED request_id=%s\nSQL:\n%s", request_id, sql)

    assert last_error is not None
    raise last_error
