"""Plan-to-DuckDB compiler for common cricket analytics operations."""

from __future__ import annotations

import re
from typing import Any


def _literal(value: Any) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _like(value: str) -> str:
    escaped = str(value).replace("'", "''")
    return f"ILIKE '%{escaped}%'"


def _entity_match(column: str, value: Any) -> str:
    """Match a resolved canonical scorecard label exactly, case-insensitively."""
    escaped = str(value).replace("'", "''")
    return f"{column} ILIKE '{escaped}'"


def _canonical_team_case(column: str) -> str:
    """Return a CASE expression mapping historical team labels to franchises.

    Team labels in Cricsheet change over time (for example, Royal Challengers
    Bangalore and Royal Challengers Bengaluru). Counts and lists must group
    those labels under one stable franchise identity while leaving unknown
    labels untouched. Ambiguous aliases are deliberately excluded.
    """
    from backend.entities.resolver import load_aliases, normalize_key

    alias_targets: dict[str, set[str]] = {}
    for canonical, aliases in load_aliases().get("teams", {}).items():
        values = [canonical, *(aliases if isinstance(aliases, list) else [])]
        for value in values:
            key = normalize_key(str(value))
            if key:
                alias_targets.setdefault(key, set()).add(str(canonical))

    by_canonical: dict[str, list[str]] = {}
    for alias, targets in alias_targets.items():
        if len(targets) == 1:
            canonical = next(iter(targets))
            by_canonical.setdefault(canonical, []).append(alias)

    branches: list[str] = []
    for canonical in sorted(by_canonical, key=str.casefold):
        aliases = sorted(set(by_canonical[canonical]))
        literals = ", ".join(_literal(alias) for alias in aliases)
        branches.append(
            f"WHEN LOWER(TRIM(CAST({column} AS VARCHAR))) IN ({literals}) "
            f"THEN {_literal(canonical)}"
        )

    if not branches:
        return column
    return f"CASE {' '.join(branches)} ELSE {column} END"


def _filters(plan: dict[str, Any], table_alias: str = "", source: str = "deliveries") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    clauses: list[str] = []
    if plan.get("competition"):
        clauses.append(f"{prefix}competition ILIKE {_literal(plan['competition'])}")
    if plan.get("season"):
        clauses.append(f"CAST({prefix}season AS VARCHAR) ILIKE {_literal(str(plan['season']))}")
    if plan.get("format"):
        fmt = str(plan["format"]).upper()
        match_type_expr = f"{table_alias}.match_type" if table_alias else "match_type"
        format_predicate = (
            f"UPPER(CAST({match_type_expr} AS VARCHAR)) LIKE 'T20%'" if fmt == "T20"
            else f"UPPER(CAST({match_type_expr} AS VARCHAR)) = '{fmt}'"
        )
        if source == "matches":
            clauses.append(format_predicate)
        else:
            match_id = f"{table_alias}.match_id" if table_alias else "deliveries.match_id"
            dataset_id = f"{table_alias}.dataset_id" if table_alias else "deliveries.dataset_id"
            clauses.append(
                "EXISTS (SELECT 1 FROM matches AS m WHERE "
                f"m.match_id={match_id} AND m.dataset_id={dataset_id} AND "
                + ("UPPER(CAST(m.match_type AS VARCHAR)) LIKE 'T20%'" if fmt == "T20" else f"UPPER(CAST(m.match_type AS VARCHAR)) = '{fmt}'")
                + ")"
            )
    return " AND ".join(clauses)


def _where(plan: dict[str, Any], table_alias: str = "", source: str = "deliveries") -> str:
    parts = ["1=1"]
    filters = _filters(plan, table_alias, source)
    if filters:
        parts.append(filters)
    return " AND ".join(parts)


def compile_query_plan(plan: dict[str, Any]) -> str | None:
    """Compile a supported structured plan into a single read-only SELECT."""
    operation = plan.get("operation")
    entity = plan.get("entity")
    if operation in {"player_runs", "player_wickets", "player_strike_rate"}:
        if not entity:
            return None
        if operation == "player_runs":
            column, predicate, label = "SUM(batter_runs)", f"{_entity_match('batter', entity)}", "total_runs"
            group = ""
        elif operation == "player_wickets":
            column, predicate, label = "SUM(bowler_wickets)", f"{_entity_match('bowler', entity)}", "total_wickets"
            group = ""
        else:
            column = "ROUND(100.0 * SUM(batter_runs) / NULLIF(SUM(balls_faced), 0), 2)"
            predicate, label, group = f"{_entity_match('batter', entity)}", "strike_rate", ""
        where = _where(plan)
        return (
            f"SELECT {column} AS {label} FROM deliveries WHERE {where} "
            f"AND {predicate}"
        )

    if operation == "player_economy_rate":
        if not entity:
            return None
        where = _where(plan)
        return (
            "SELECT ROUND(6.0 * SUM(bowler_runs_conceded) / "
            "NULLIF(COUNT(*) FILTER (WHERE is_legal_delivery), 0), 2) AS economy_rate "
            "FROM deliveries WHERE " + where + f" AND {_entity_match('bowler', entity)}"
        )

    if operation == "player_matches":
        if not entity:
            return None
        where = _where(plan)
        return (
            "SELECT COUNT(DISTINCT CAST(dataset_id AS VARCHAR) || ':' || CAST(match_id AS VARCHAR)) "
            "AS matches_played FROM deliveries WHERE " + where +
            f" AND ({_entity_match('batter', entity)} OR {_entity_match('bowler', entity)})"
        )

    if operation == "player_teams":
        if not entity:
            return None
        # Include both batting and bowling appearances and preserve dataset IDs to
        # prevent match-ID collisions between separately imported dataset versions.
        where = _where(plan)
        return (
            "WITH player_teams AS ("
            "SELECT dataset_id, match_id, match_date, batting_team AS team FROM deliveries "
            f"WHERE {where} AND {_entity_match('batter', entity)} UNION ALL "
            "SELECT dataset_id, match_id, match_date, bowling_team AS team FROM deliveries "
            f"WHERE {where} AND {_entity_match('bowler', entity)}"
            ") SELECT team, COUNT(DISTINCT CAST(dataset_id AS VARCHAR) || ':' || CAST(match_id AS VARCHAR)) "
            "AS matches_played, MAX(CAST(match_date AS VARCHAR)) AS last_seen "
            "FROM player_teams WHERE team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> '' "
            "GROUP BY team ORDER BY last_seen DESC NULLS LAST, matches_played DESC, team LIMIT 50"
        )

    if operation == "rank_players":
        metric = plan.get("metric")
        group = plan.get("group_by")
        rank = max(1, min(int(plan.get("rank") or 1), 100))
        limit = max(1, min(int(plan.get("limit") or 1), 50))
        if metric in {"batter_runs", "strike_rate"}:
            entity_column = "batter"
            total_expr = "SUM(batter_runs)"
            select = "batter AS player_name, SUM(batter_runs) AS total_runs"
            if metric == "strike_rate":
                select += ", SUM(balls_faced) AS balls_faced, " \
                    "ROUND(100.0 * SUM(batter_runs) / NULLIF(SUM(balls_faced), 0), 2) AS strike_rate"
                metric_order = "strike_rate"
            else:
                metric_order = "total_runs"
        elif metric in {"bowler_wickets", "wickets"}:
            entity_column = "bowler"
            select = "bowler AS player_name, SUM(bowler_wickets) AS total_wickets"
            metric_order = "total_wickets"
        elif metric == "economy_rate":
            entity_column = "bowler"
            select = (
                "bowler AS player_name, SUM(bowler_runs_conceded) AS runs_conceded, "
                "COUNT(*) FILTER (WHERE is_legal_delivery) AS legal_balls, "
                "ROUND(6.0 * SUM(bowler_runs_conceded) / NULLIF(COUNT(*) FILTER (WHERE is_legal_delivery), 0), 2) AS economy_rate"
            )
            metric_order = "economy_rate"
        else:
            return None
        where = _where(plan)
        offset = rank - 1
        # For a top-N list, return N rows. For an ordinal rank, return one row at OFFSET.
        if limit > 1 and rank == 1:
            tail = f"LIMIT {limit}"
        else:
            tail = f"LIMIT 1 OFFSET {offset}"
        direction = str(plan.get("sort_direction") or ("asc" if metric == "economy_rate" else "desc")).upper()
        if direction not in {"ASC", "DESC"}:
            direction = "DESC"
        return (
            f"SELECT {select} FROM deliveries WHERE {where} "
            f"AND {entity_column} IS NOT NULL GROUP BY {entity_column} "
            f"ORDER BY {metric_order} {direction} NULLS LAST, {entity_column} ASC {tail}"
        )

    if operation == "team_count" or operation == "team_list":
        # Canonicalize each side before DISTINCT/GROUP BY so a renamed franchise
        # is counted once across all imported seasons and dataset versions.
        team_union = (
            f"SELECT {_canonical_team_case('team1')} AS team, competition, season, match_type FROM matches "
            f"UNION ALL SELECT {_canonical_team_case('team2')} AS team, competition, season, match_type FROM matches"
        )
        where = _where(plan, source="matches")
        if operation == "team_count":
            return (
                f"SELECT COUNT(DISTINCT team) AS team_count FROM ({team_union}) AS team_rows "
                f"WHERE {where} AND team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> ''"
            )
        return (
            f"SELECT DISTINCT team FROM ({team_union}) AS team_rows "
            f"WHERE {where} AND team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> '' "
            "ORDER BY team LIMIT 200"
        )

    if operation == "competition_list":
        return (
            "SELECT competition, COUNT(*) AS match_count FROM matches WHERE competition IS NOT NULL "
            "AND TRIM(CAST(competition AS VARCHAR)) <> '' "
            "GROUP BY competition ORDER BY match_count DESC, competition ASC LIMIT 200"
        )

    if operation == "match_count":
        return f"SELECT COUNT(*) AS total_matches FROM matches WHERE {_where(plan, source='matches')}"

    if operation == "team_wins":
        where = _where(plan, source="matches")
        team = plan.get("entity")
        if team:
            where += f" AND winner {_like(team)}"
        return (
            f"SELECT winner AS team, COUNT(*) AS wins FROM matches WHERE {where} "
            "AND winner IS NOT NULL GROUP BY winner ORDER BY wins DESC, team ASC LIMIT 20"
        )

    return None
