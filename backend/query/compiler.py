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


def _player_match(plan: dict[str, Any], role: str) -> str:
    """Filter a resolved player by stable Cricsheet ID when it is available."""
    person_id = (plan.get("filters") or {}).get("player_person_id")
    if person_id:
        return f"{role}_person_id = {_literal(person_id)}"
    entity = plan.get("entity")
    return _entity_match(role, entity)


def _canonical_team_case(column: str, competition: str | None = None) -> str:
    """Canonicalize team labels only with the registry for their competition.

    The default is deliberately identity-preserving: a new competition must not
    inherit another competition's historical team aliases merely because a label matches.
    Competition-specific mappings live in cricket_aliases.json and are data, not
    application branches.
    """
    if not competition:
        return column
    from backend.entities.resolver import load_aliases, normalize_key

    resource = load_aliases()
    by_competition = resource.get("team_aliases_by_competition", {})
    if not isinstance(by_competition, dict):
        return column
    selected = next((value for key, value in by_competition.items() if normalize_key(key) == normalize_key(competition)), {})
    if not isinstance(selected, dict) or not selected:
        return column

    alias_targets: dict[str, set[str]] = {}
    for canonical, aliases in selected.items():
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
        # Match filters are denormalized onto delivery rows during Cricsheet
        # ingestion, so the compiler never needs an analytics-time table join.
        clauses.append(format_predicate)
    match_date = (plan.get("filters") or {}).get("match_date")
    if source == "matches" and match_date:
        clauses.append(f"CAST({prefix}match_date AS DATE) = DATE {_literal(match_date)}")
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
            column, predicate, label = "SUM(batter_runs)", _player_match(plan, "batter"), "total_runs"
            group = ""
        elif operation == "player_wickets":
            column, predicate, label = "SUM(bowler_wickets)", _player_match(plan, "bowler"), "total_wickets"
            group = ""
        else:
            column = "ROUND(100.0 * SUM(batter_runs) / NULLIF(SUM(balls_faced), 0), 2)"
            predicate, label, group = _player_match(plan, "batter"), "strike_rate", ""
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
            "FROM deliveries WHERE " + where + f" AND {_player_match(plan, 'bowler')}"
        )

    if operation == "player_matches":
        if not entity:
            return None
        where = _where(plan)
        return (
            "SELECT COUNT(DISTINCT CAST(dataset_id AS VARCHAR) || ':' || CAST(match_id AS VARCHAR)) "
            "AS matches_played FROM deliveries WHERE " + where +
            f" AND ({_player_match(plan, 'batter')} OR {_player_match(plan, 'bowler')})"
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
            f"WHERE {where} AND {_player_match(plan, 'batter')} UNION ALL "
            "SELECT dataset_id, match_id, match_date, bowling_team AS team FROM deliveries "
            f"WHERE {where} AND {_player_match(plan, 'bowler')}"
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
            f"SELECT {_canonical_team_case('team1', plan.get('competition'))} AS team, competition, season, match_type FROM matches "
            f"UNION ALL SELECT {_canonical_team_case('team2', plan.get('competition'))} AS team, competition, season, match_type FROM matches"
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

    if operation == "head_to_head":
        teams = (plan.get("filters") or {}).get("matchup_teams") or []
        if not isinstance(teams, list) or len(teams) != 2 or not all(str(team).strip() for team in teams):
            return None
        first, second = (str(team).strip() for team in teams)
        first_match = _like(first)
        second_match = _like(second)
        pairing = (
            f"((team1 {first_match} AND team2 {second_match}) OR "
            f"(team1 {second_match} AND team2 {first_match}))"
        )
        where = _where(plan, source="matches")
        return (
            "SELECT match_id, match_date, team1, team2, winner, competition, season "
            f"FROM matches WHERE {pairing} AND {where} "
            "ORDER BY CAST(match_date AS DATE) ASC NULLS LAST, match_id ASC"
        )

    if operation == "latest_match":
        where = _where(plan, source="matches")
        return (
            "SELECT match_date, team1, team2, winner, competition, season FROM matches "
            f"WHERE {where} ORDER BY CAST(match_date AS DATE) DESC NULLS LAST, match_id DESC LIMIT 1"
        )

    if operation == "team_win_rate":
        # Both sides of a fixture count as an appearance.  The same
        # competition-specific canonicalisation is applied to a side and the
        # recorded winner before comparing them, so renamed franchises are not
        # split into separate historical teams.
        team1 = _canonical_team_case("team1", plan.get("competition"))
        team2 = _canonical_team_case("team2", plan.get("competition"))
        winner = _canonical_team_case("winner", plan.get("competition"))
        team_union = (
            f"SELECT {team1} AS team, {winner} AS winner, competition, season, match_type FROM matches "
            f"UNION ALL SELECT {team2} AS team, {winner} AS winner, competition, season, match_type FROM matches"
        )
        where = _where(plan, source="matches")
        rank = max(1, min(int(plan.get("rank") or 1), 100))
        limit = max(1, min(int(plan.get("limit") or 1), 50))
        tail = f"LIMIT {limit}" if limit > 1 and rank == 1 else f"LIMIT 1 OFFSET {rank - 1}"
        return (
            "SELECT team, COUNT(*) AS matches_played, "
            "ROUND(100.0 * SUM(CASE WHEN winner = team THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) "
            f"AS win_percentage FROM ({team_union}) AS team_rows WHERE {where} "
            "AND team IS NOT NULL AND TRIM(CAST(team AS VARCHAR)) <> '' "
            f"GROUP BY team ORDER BY win_percentage DESC NULLS LAST, matches_played DESC, team ASC {tail}"
        )

    if operation == "team_wins":
        where = _where(plan, source="matches")
        team = plan.get("entity")
        # Apply the same competition-specific historical-name normalization used
        # by team inventories. Without a registry for this competition, preserve
        # the source winner value exactly.
        winner_expr = _canonical_team_case("winner", plan.get("competition"))
        if team:
            where += f" AND {winner_expr} {_like(team)}"
        rank = max(1, min(int(plan.get("rank") or 1), 100))
        limit = max(1, min(int(plan.get("limit") or 1), 50))
        tail = f"LIMIT {limit}" if limit > 1 and rank == 1 else f"LIMIT 1 OFFSET {rank - 1}"
        return (
            f"SELECT {winner_expr} AS team, COUNT(*) AS wins FROM matches WHERE {where} "
            f"AND winner IS NOT NULL GROUP BY {winner_expr} ORDER BY wins DESC, team ASC {tail}"
        )

    return None
