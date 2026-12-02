"""Cricsheet JSON parser. It does not write/replace database tables itself."""

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

BOWLER_CREDITED_DISMISSALS = {
    "bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"
}


def _first(values: Any) -> Any:
    return values[0] if isinstance(values, list) and values else None


def _event_match_number(event: dict[str, Any]) -> str | None:
    """Preserve numeric and labelled fixture numbers without pandas float coercion."""
    value = event.get("match_number")
    if value is None or value == "":
        return None
    return str(value).strip() or None


def _parse_match(match_data: dict[str, Any], match_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    info = match_data.get("info", {})
    teams = info.get("teams", [])
    dates = info.get("dates", [])
    event = info.get("event") or {}
    outcome = info.get("outcome") or {}
    toss = info.get("toss") or {}
    outcome_by = outcome.get("by") or {}
    registry_people = ((info.get("registry") or {}).get("people") or {})

    def person_id(label: Any) -> str | None:
        """Return Cricsheet's stable person ID for a scorecard label, when present."""
        value = registry_people.get(str(label)) if label is not None else None
        return str(value).strip() or None if value else None

    match = {
        "match_id": str(match_id),
        "match_date": _first(dates),
        "season": str(info.get("season", "")),
        "competition": event.get("name"),
        # These fields are present in Cricsheet's source event object and are
        # required for fixture-number, playoff and final questions.  Retaining
        # the complete event payload also gives future schema upgrades a
        # provenance-preserving source without reinterpreting the raw archive.
        "event_match_number": _event_match_number(event),
        "event_stage": event.get("stage"),
        "event_json": json.dumps(event, ensure_ascii=False, sort_keys=True),
        "match_type": info.get("match_type"),
        "gender": info.get("gender"),
        "venue": info.get("venue"),
        "city": info.get("city"),
        "team1": teams[0] if teams else None,
        "team2": teams[1] if len(teams) > 1 else None,
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        "winner": outcome.get("winner"),
        "outcome_by_runs": outcome_by.get("runs"),
        "outcome_by_wickets": outcome_by.get("wickets"),
        "outcome_method": outcome.get("method"),
        "player_of_match": ", ".join(info.get("player_of_match", [])) or None,
        "match_result": "no result" if outcome.get("result") == "no result" else (
            "tie" if outcome.get("result") == "tie" else ("completed" if outcome.get("winner") else "unknown")
        ),
    }

    deliveries: list[dict[str, Any]] = []
    for innings_number, innings in enumerate(match_data.get("innings", []), start=1):
        batting_team = innings.get("team")
        bowling_team = next((team for team in teams if team != batting_team), None)
        is_super_over = bool(innings.get("super_over", False))
        for over in innings.get("overs", []):
            for delivery_number, delivery in enumerate(over.get("deliveries", []), start=1):
                runs = delivery.get("runs", {}) or {}
                extras = delivery.get("extras", {}) or {}
                wickets = delivery.get("wickets", []) or []
                kinds = [str(w.get("kind", "")).strip().lower() for w in wickets]
                bowler_wickets = sum(kind in BOWLER_CREDITED_DISMISSALS for kind in kinds)
                is_wide = "wides" in extras
                is_no_ball = "noballs" in extras
                total_runs = int(runs.get("total", 0) or 0)
                bowler_runs = (
                    total_runs
                    - int(extras.get("byes", 0) or 0)
                    - int(extras.get("legbyes", 0) or 0)
                    - int(extras.get("penalty", 0) or 0)
                )
                deliveries.append({
                    "match_id": str(match_id),
                    "match_date": match["match_date"],
                    "season": match["season"],
                    "competition": match["competition"],
                    "match_type": match["match_type"],
                    "gender": match["gender"],
                    "event_match_number": match["event_match_number"],
                    "event_stage": match["event_stage"],
                    "innings_number": innings_number,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "over_number": int(over.get("over", 0) or 0),
                    "delivery_number": delivery_number,
                    "batter": delivery.get("batter"),
                    "batter_person_id": person_id(delivery.get("batter")),
                    "bowler": delivery.get("bowler"),
                    "bowler_person_id": person_id(delivery.get("bowler")),
                    "non_striker": delivery.get("non_striker"),
                    "non_striker_person_id": person_id(delivery.get("non_striker")),
                    "batter_runs": int(runs.get("batter", 0) or 0),
                    "extras_runs": int(runs.get("extras", 0) or 0),
                    "total_runs": total_runs,
                    "extras_json": json.dumps(extras, ensure_ascii=False),
                    "is_wide": is_wide,
                    "is_no_ball": is_no_ball,
                    "is_legal_delivery": not is_wide and not is_no_ball,
                    "balls_faced": 0 if is_wide else 1,
                    "bowler_runs_conceded": bowler_runs,
                    "is_wicket": bool(wickets),
                    "wicket_kind": _first(kinds),
                    "wicket_kinds_json": json.dumps(kinds, ensure_ascii=False),
                    "wickets_json": json.dumps(wickets, ensure_ascii=False),
                    "player_out": _first([w.get("player_out") for w in wickets]),
                    "player_out_person_id": person_id(_first([w.get("player_out") for w in wickets])),
                    "wicket_count": len(wickets),
                    "bowler_wickets": bowler_wickets,
                    "is_super_over": is_super_over,
                })
    return match, deliveries


def parse_zip_to_frames(zip_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    matches: list[dict[str, Any]] = []
    deliveries: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as archive:
        json_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".json")
            and not name.startswith("__MACOSX/")
            and not Path(name).name.startswith(".")
        ]
        if not json_files:
            raise ValueError("No Cricsheet JSON match files were found in the ZIP.")
        for filename in json_files:
            try:
                match_data = json.loads(archive.read(filename))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid JSON in archive member: {filename}") from exc
            match, match_deliveries = _parse_match(match_data, Path(filename).stem)
            matches.append(match)
            deliveries.extend(match_deliveries)
    return pd.DataFrame(matches), pd.DataFrame(deliveries)
