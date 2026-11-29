"""Data-driven SQL result presentation; no precomputed cricket answers."""

from __future__ import annotations

from typing import Any

METRIC_LABELS = {
    "batter_runs": "batting runs",
    "bowler_wickets": "bowler-credited wickets",
    "matches_played": "matches played",
    "strike_rate": "strike rate",
    "economy_rate": "economy rate",
    "wins": "wins",
    "matches": "matches",
    "distinct_team_names": "distinct IPL franchises",
    "team_names": "IPL franchises",
    "match_count_by_competition": "matches by competition",
}
VALUE_COLUMNS = {
    "total_runs": ("batting runs", "runs"),
    "total_wickets": ("bowler-credited wickets", "wickets"),
    "matches_played": ("matches played", "matches"),
    "team_count": ("distinct IPL franchises", "franchises"),
    "total_matches": ("matches", "matches"),
    "strike_rate": ("strike rate", "runs per 100 balls"),
}


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def _markdown_table(rows: list[dict[str, Any]], max_rows: int = 50) -> str:
    if not rows:
        return ""
    columns = list(rows[0].keys())
    header = "| " + " | ".join(str(column).replace("_", " ").title() for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_fmt(row.get(column)) for column in columns) + " |"
        for row in rows[:max_rows]
    ]
    return "\n".join([header, separator, *body])


def format_sql_answer(plan: dict[str, Any], sql_result: dict[str, Any]) -> str:
    """Render results based only on query-plan metadata and executed rows."""
    rows = sql_result.get("rows") or []
    operation = plan.get("operation")
    entity = plan.get("entity")
    competition = plan.get("competition")
    metric = plan.get("metric")
    qualifiers = []
    if competition:
        qualifiers.append(str(competition))
    elif sql_result.get("dataset_scope") == "all":
        qualifiers.append("all imported dataset versions")
    if operation in {"team_count", "team_list"} and not plan.get("season"):
        qualifiers.append("all imported IPL seasons")
    if plan.get("season"):
        qualifiers.append(f"season {plan['season']}")
    if plan.get("format"):
        qualifiers.append(str(plan["format"]))
    qualifier_text = f" ({', '.join(qualifiers)})" if qualifiers else ""

    if not rows:
        return f"No matching records were found{qualifier_text}. The query ran successfully but returned no rows."

    first = rows[0]

    # Ranked results must be handled before generic aggregate columns. A top-1
    # ranking contains one row too, but must name the player and their metric.
    if operation == "rank_players":
        rank = int(plan.get("rank") or 1)
        limit = int(plan.get("limit") or 1)
        metric_column = {
            "batter_runs": "total_runs",
            "bowler_wickets": "total_wickets",
            "strike_rate": "strike_rate",
            "economy_rate": "economy_rate",
        }.get(metric)
        if metric_column not in first:
            metric_column = next((name for name in ("total_runs", "total_wickets", "strike_rate", "economy_rate") if name in first), None)
        metric_value = _fmt(first.get(metric_column)) if metric_column else ""
        label = METRIC_LABELS.get(metric or "", str(metric or "result").replace("_", " "))
        if len(rows) == 1 and limit == 1:
            player = first.get("player_name") or first.get("batter") or first.get("bowler") or "The player"
            position = {1: "1st", 2: "2nd", 3: "3rd"}.get(rank, f"{rank}th")
            return f"**{player}** is ranked **{position}**{qualifier_text} with **{metric_value} {label}**."
        return f"Ranking by {label}{qualifier_text}:\n\n{_markdown_table(rows)}"

    if operation == "player_runs" and entity and "total_runs" in first:
        return f"**{entity}** has **{_fmt(first.get('total_runs'))} batting runs**{qualifier_text}."
    if operation == "player_wickets" and entity and "total_wickets" in first:
        return f"**{entity}** has taken **{_fmt(first.get('total_wickets'))} bowler-credited wickets**{qualifier_text}."
    if operation == "player_matches" and entity and "matches_played" in first:
        return f"**{entity}** appears in **{_fmt(first.get('matches_played'))} distinct matches**{qualifier_text}."
    if operation == "player_strike_rate" and entity and "strike_rate" in first:
        return f"**{entity}** has a batting strike rate of **{_fmt(first.get('strike_rate'))}** runs per 100 balls{qualifier_text}."
    if operation == "player_economy_rate" and entity and "economy_rate" in first:
        return f"**{entity}** has a bowling economy rate of **{_fmt(first.get('economy_rate'))}** runs per over{qualifier_text}."

    if operation == "team_list":
        # The compiler returns separate latest-season and all-time lists. This
        # makes a short question such as "list all IPL teams" useful without
        # silently mixing current-season sides with defunct historical franchises.
        latest_rows = [row for row in rows if row.get("team_scope") == "latest_season"]
        historical_rows = [row for row in rows if row.get("team_scope") == "all_time"]

        def render_team_rows(team_rows: list[dict[str, Any]]) -> str:
            names = sorted({str(row.get("team")) for row in team_rows if row.get("team")})
            return "\n".join(f"{index}. {team}" for index, team in enumerate(names, start=1))

        latest_names = {str(row.get("team")) for row in latest_rows if row.get("team")}
        historical_names = {str(row.get("team")) for row in historical_rows if row.get("team")}
        latest_season = next((row.get("season") for row in latest_rows if row.get("season")), None)
        sections: list[str] = []

        # Backward-compatible rendering for legacy SQL result rows that only had
        # a `team` column and therefore do not include a team_scope marker.
        if not latest_rows and not historical_rows:
            legacy_names = sorted({str(row.get("team")) for row in rows if row.get("team")})
            if legacy_names:
                legacy_listing = "\n".join(
                    f"{index}. {team}" for index, team in enumerate(legacy_names, start=1)
                )
                return (
                    f"Found **{len(legacy_names)} distinct IPL franchises**{qualifier_text}:\n\n"
                    f"{legacy_listing}\n\n"
                    "Historical franchise name changes are consolidated using the project alias registry."
                )

        if plan.get("season"):
            names = sorted(latest_names or historical_names)
            listing = "\n".join(f"{index}. {team}" for index, team in enumerate(names, start=1))
            return f"Found **{len(names)} IPL franchises** in season **{plan['season']}**{qualifier_text}:\n\n{listing}"

        if latest_names:
            latest_listing = render_team_rows(latest_rows)
            season_label = f"season **{latest_season}**" if latest_season else "the latest season present in the imported data"
            sections.append(f"**Latest imported IPL {season_label} — {len(latest_names)} franchises**\n\n{latest_listing}")
        if historical_names:
            history_listing = render_team_rows(historical_rows)
            sections.append(
                f"**Across all imported IPL seasons — {len(historical_names)} franchise identities**\n\n{history_listing}"
            )
        if not sections:
            return f"No IPL franchise records were found{qualifier_text}."
        return "\n\n".join(sections) + "\n\nHistorical franchise name changes are consolidated using the project alias registry."

    if operation == "team_count":
        latest_count = first.get("latest_season_team_count")
        # Keep compatibility with older result payloads that exposed team_count.
        historical_count = first.get("all_time_franchise_count")
        if historical_count is None:
            historical_count = first.get("team_count")
        latest_season = first.get("latest_season")
        if plan.get("season"):
            count = latest_count if latest_count is not None else historical_count
            return f"The imported IPL data contains **{_fmt(count)} franchises** in season **{plan['season']}**{qualifier_text}. Historical names for the same franchise are consolidated."
        if latest_count is not None and historical_count is not None:
            season_label = f"**{latest_season}**" if latest_season else "the latest season present in the imported data"
            return (
                f"The latest imported IPL {season_label} has **{_fmt(latest_count)} franchises**. "
                f"Across all imported IPL seasons, **{_fmt(historical_count)} distinct franchise identities** appear. "
                "Historical name changes are consolidated, so a renamed franchise is counted once. "
                "The all-time figure is not the current-season roster count."
            )
        return (
            f"There are **{_fmt(historical_count)} distinct IPL franchises**{qualifier_text}. "
            "Historical franchise name changes are consolidated, so a renamed team is counted once. "
            "This is not the current-season roster count."
        )

    if operation == "player_teams":
        latest = first.get("team")
        last_seen = str(first.get("last_seen") or "date unavailable")[:10]
        lead = f"The most recently observed franchise for **{entity}** is **{latest}** (last seen {last_seen}){qualifier_text}. This describes the imported records, not necessarily the player's current affiliation."
        return lead + "\n\nRecorded appearances:\n\n" + _markdown_table(rows)

    if operation == "competition_list":
        return "Competitions represented in the imported match data:\n\n" + _markdown_table(rows)

    if operation == "team_wins":
        return "Match wins by franchise (historical team names consolidated):\n\n" + _markdown_table(rows)

    if operation == "match_count" and "total_matches" in first:
        return f"There are **{_fmt(first.get('total_matches'))} matches**{qualifier_text}."

    # Generic tabular fallback supports new query operations without a canned
    # answer branch for every possible question.
    return f"Query result{qualifier_text}:\n\n{_markdown_table(rows)}"
