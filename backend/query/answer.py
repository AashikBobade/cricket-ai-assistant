"""Deterministic, plan-aware rendering for structured Cricket AI results."""

from __future__ import annotations

from typing import Any

from backend.entities.resolver import player_identity_record

METRIC_LABELS = {
    "batter_runs": "batting runs",
    "bowler_wickets": "bowler-credited wickets",
    "matches_played": "matches played",
    "strike_rate": "strike rate",
    "economy_rate": "economy rate",
    "wins": "wins",
    "matches": "matches",
    "distinct_team_names": "distinct teams",
    "team_names": "teams",
    "match_count_by_competition": "matches by competition",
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


def _scope_phrase(plan: dict[str, Any], sql_result: dict[str, Any]) -> str:
    competition = plan.get("competition")
    season = plan.get("season")
    format_value = plan.get("format")
    operation = plan.get("operation")
    parts: list[str] = []
    if operation in {"team_count", "team_list"} and competition and not season:
        parts.append(f"all imported {competition} seasons")
    else:
        if competition:
            parts.append(str(competition))
        if season:
            parts.append(f"season {season}")
    if format_value:
        parts.append(str(format_value))
    if not parts:
        scope = str(sql_result.get("dataset_scope") or "all")
        parts.append("all imported competition records" if scope == "all" else "the selected dataset")
    return ", ".join(parts)


def format_player_identity_answer(scorecard_label: str) -> str:
    """Answer identity questions from curated metadata, never from model inference."""
    record = player_identity_record(scorecard_label)
    if not record:
        return (
            f"The imported scorecard label is **{scorecard_label}**. "
            "I can resolve this label for statistics, but the curated identity registry "
            "does not currently contain a verified full-name or nickname record for it."
        )

    full_name = str(record.get("full_name") or scorecard_label)
    nicknames = [str(name) for name in record.get("nicknames", []) if str(name).strip()]
    if nicknames:
        known_names = ", ".join(f"**{name}**" for name in nicknames)
        nickname_text = f"The registry also lists: {known_names}."
    else:
        nickname_text = "No additional nickname is recorded in the registry."
    sources = record.get("sources", [])
    source_links: list[str] = []
    if isinstance(sources, list):
        for source in sources:
            if not isinstance(source, dict):
                continue
            supports = [str(item).casefold() for item in source.get("supports", [])]
            if nicknames and not any(name.casefold() in supports for name in nicknames):
                continue
            name = str(source.get("name") or "Reference")
            url = str(source.get("url") or "")
            if url.startswith(("https://", "http://")):
                source_links.append(f"[{name}]({url})")
    if source_links:
        source_text = " Source references recorded for this nickname: " + "; ".join(dict.fromkeys(source_links)) + "."
    else:
        source_text = " No external source is recorded for this identity entry."
    return (
        f"**{scorecard_label}** is the scorecard label for **{full_name}**. "
        f"{nickname_text} These identity details come from the project's curated local player-alias "
        "registry; they are not fields from the imported Cricsheet match records and the references "
        "are not fetched live at answer time."
        f"{source_text} Performance statistics are queried separately from the imported match data."
    )


def format_sql_answer(plan: dict[str, Any], sql_result: dict[str, Any]) -> str:
    """Render results using the executed rows and the authoritative structured plan."""
    rows = sql_result.get("rows") or []
    operation = plan.get("operation")
    entity = plan.get("entity")
    competition = plan.get("competition")
    metric = plan.get("metric")
    scope_text = _scope_phrase(plan, sql_result)
    qualifier_text = f" ({scope_text})" if scope_text else ""

    query_results = sql_result.get("query_results") or []
    if len(query_results) > 1:
        if sql_result.get("bundle_mode") == "keyed" and rows:
            sections: list[str] = []
            for fixture_index, grouped_row in enumerate(rows, start=1):
                fixture: dict[str, Any] | None = None
                for query in query_results:
                    payloads = grouped_row.get(query.get("name")) or []
                    fixture = next((
                        payload for payload in payloads
                        if isinstance(payload, dict)
                        and {"team1", "team2"}.issubset(payload)
                    ), None)
                    if fixture:
                        break
                if fixture:
                    date = str(fixture.get("match_date") or "date unavailable")[:10]
                    heading = f"### {fixture['team1']} vs {fixture['team2']} — {date}"
                    if fixture.get("winner"):
                        heading += f" ({fixture['winner']} won)"
                else:
                    heading = f"### Fixture {fixture_index}"

                details = [heading]
                for query in query_results:
                    payloads = grouped_row.get(query.get("name")) or []
                    if not payloads:
                        continue
                    visible_rows = [
                        {
                            key: value for key, value in payload.items()
                            if str(key).casefold() not in {"dataset_id", "match_id"}
                        }
                        for payload in payloads
                        if isinstance(payload, dict)
                        and not {"team1", "team2"}.issubset(payload)
                    ]
                    if visible_rows:
                        title = str(query.get("purpose") or query.get("name") or "Result").strip()
                        details.append(f"**{title}**\n\n{_markdown_table(visible_rows)}")
                sections.append("\n\n".join(details))
            return "\n\n".join(sections)

        sections: list[str] = []
        for query in query_results:
            title = str(query.get("purpose") or query.get("name") or "Query result").strip()
            result_rows = query.get("rows") or []
            if not result_rows:
                body = "No matching rows were returned."
            elif len(result_rows) == 1 and {"team1", "team2", "winner"}.issubset(result_rows[0]):
                fixture = result_rows[0]
                date = str(fixture.get("match_date") or "date unavailable")[:10]
                winner = fixture.get("winner")
                body = (
                    f"**{fixture['team1']} vs {fixture['team2']}** on **{date}**; "
                    + (f"**{winner}** won." if winner else "the imported record has no winner.")
                )
            else:
                visible_rows = [
                    {
                        key: value for key, value in row.items()
                        if str(key).casefold() not in {"dataset_id", "match_id", "_query_name"}
                    }
                    for row in result_rows
                ]
                body = _markdown_table(visible_rows)
            sections.append(f"### {title}\n\n{body}")
        return "\n\n".join(sections)

    if not rows:
        match_date = (plan.get("filters") or {}).get("match_date")
        if match_date:
            return f"No matching records were found for **{match_date}**{qualifier_text}. The query ran successfully but returned no rows."
        return f"No matching records were found{qualifier_text}. The query ran successfully but returned no rows."

    first = rows[0]

    # Tool-planned player queries retain an authoritative resolved scorecard
    # label in the plan even though they are not mapped to a legacy operation.
    if plan.get("entity_type") == "player" and plan.get("entity"):
        if "total_runs" in first:
            value = first.get("total_runs")
            if value is None:
                return f"No batting records were found for **{plan['entity']}**{qualifier_text}."
            return f"**{plan['entity']}** has **{_fmt(value)} batting runs**{qualifier_text}."
        if "total_wickets" in first:
            value = first.get("total_wickets")
            if value is None:
                return f"No bowler-credited wicket records were found for **{plan['entity']}**{qualifier_text}."
            return f"**{plan['entity']}** has taken **{_fmt(value)} bowler-credited wickets**{qualifier_text}."
        if "economy_rate" in first:
            value = first.get("economy_rate")
            if value is None:
                return f"No bowling economy-rate record was found for **{plan['entity']}**{qualifier_text}."
            return f"**{plan['entity']}** has a bowling economy rate of **{_fmt(value)}** runs per over{qualifier_text}."
        if "strike_rate" in first:
            value = first.get("strike_rate")
            if value is None:
                return f"No batting strike-rate record was found for **{plan['entity']}**{qualifier_text}."
            return f"**{plan['entity']}** has a batting strike rate of **{_fmt(value)}** runs per 100 balls{qualifier_text}."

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
            metric_column = next(
                (name for name in ("total_runs", "total_wickets", "strike_rate", "economy_rate") if name in first),
                None,
            )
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
        names = sorted({str(row.get("team")).strip() for row in rows if row.get("team")})
        if not names:
            return f"No teams were found in {scope_text}."
        listing = "\n".join(f"{index}. {name}" for index, name in enumerate(names, start=1))
        return f"Found **{len(names)} teams ({len(names)} distinct team names)** in **{scope_text}**:\n\n{listing}"

    if operation == "team_count":
        count = first.get("team_count", first.get("distinct_team_count"))
        if count is None:
            return f"The team-count query returned an unexpected result shape: {_markdown_table(rows)}"
        return f"There are **{_fmt(count)} distinct teams** in **{scope_text}**."

    if operation == "latest_match" and {"team1", "team2", "winner"}.issubset(first):
        date = str(first.get("match_date") or "date unavailable")[:10]
        winner = first.get("winner")
        if winner:
            return (
                f"The latest recorded match{qualifier_text} was **{first['team1']} vs {first['team2']}** "
                f"on **{date}**; **{winner}** won."
            )
        return (
            f"The latest recorded match{qualifier_text} was **{first['team1']} vs {first['team2']}** "
            f"on **{date}**. The imported record has no winner."
        )

    is_head_to_head = operation == "head_to_head" or bool(
        (plan.get("filters") or {}).get("matchup_teams")
    )
    if is_head_to_head and {"team1", "team2", "winner"}.issubset(first):
        if len(rows) == 1:
            date = str(first.get("match_date") or "date unavailable")[:10]
            winner = first.get("winner")
            if winner:
                return (
                    f"In the recorded **{first['team1']} vs {first['team2']}** fixture on **{date}**"
                    f"{qualifier_text}, **{winner}** won."
                )
            return (
                f"The recorded **{first['team1']} vs {first['team2']}** fixture on **{date}**"
                f"{qualifier_text} has no winner recorded."
            )
        return (
            f"I found **{len(rows)} recorded head-to-head fixtures**{qualifier_text}. "
            "Here are the results in the imported data:\n\n"
            + _markdown_table([
                {
                    key: row.get(key)
                    for key in ("match_date", "team1", "team2", "winner", "competition", "season")
                    if key in row
                }
                for row in rows
            ])
        )

    if operation == "team_win_rate" and "team" in first and "win_percentage" in first:
        return (
            f"**{first['team']}** has the highest win percentage at "
            f"**{_fmt(first['win_percentage'])}%** across **{_fmt(first.get('matches_played'))} matches**"
            f"{qualifier_text}."
        )

    if operation == "player_teams":
        latest = first.get("team")
        last_seen = str(first.get("last_seen") or "date unavailable")[:10]
        lead = (
            f"The most recently observed team for **{entity}** is **{latest}** "
            f"(last seen {last_seen}){qualifier_text}. This describes the imported records, "
            "not necessarily the player's current affiliation."
        )
        return lead + "\n\nRecorded appearances:\n\n" + _markdown_table(rows)

    if "total_matches" in first:
        return f"There are **{_fmt(first.get('total_matches'))} matches** in {scope_text}."
    if "total_runs" in first and first.get("total_runs") is None:
        return f"No matching batting records were found{qualifier_text}."
    if "total_wickets" in first and first.get("total_wickets") is None:
        return f"No matching bowler-credited wicket records were found{qualifier_text}."
    if "matches" in first and "competition" in first:
        return _markdown_table(rows)
    if "wins" in first and "team" in first:
        return f"**{first['team']}** has **{_fmt(first['wins'])} wins**{qualifier_text}."
    return f"Query result{qualifier_text}:\n\n{_markdown_table(rows)}"
