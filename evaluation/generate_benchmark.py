"""Generate the deterministic 250-case Cricket AI query-planning benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.query.planner import parse_question
OUT = ROOT / "evaluation" / "datasets" / "benchmark_250.json"
COMPETITIONS = ["Indian Premier League", "SA20"]


def plan_for(question: str) -> dict:
    return parse_question(
        question,
        available_competitions=COMPETITIONS,
        allow_dynamic_player_lookup=False,
    ).to_dict()


def add(cases: list[dict], case_id: str, category: str, question: str, expected: dict, history=None) -> None:
    item = {
        "id": case_id,
        "category": category,
        "question": question,
        "expected": expected,
    }
    if history:
        item["history"] = history
    cases.append(item)


def expected(**kwargs) -> dict:
    return kwargs


def previous_context(question: str, rows: list[dict] | None = None) -> list[dict]:
    plan = plan_for(question)
    return [
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": "Previous answer from evaluation fixture.",
            "rows": rows or [],
            "query_plan": plan,
        },
    ]


def build() -> list[dict]:
    cases: list[dict] = []
    idx = 1

    # ------------------------------------------------------------------
    # 100 structured-data queries
    # ------------------------------------------------------------------
    player_aliases = [
        "Rohit Sharma", "Virat Kohli", "Shikhar Dhawan", "KL Rahul", "MS Dhoni",
        "Suresh Raina", "David Warner", "AB de Villiers", "Chris Gayle", "Shane Watson",
        "Ajinkya Rahane", "Ambati Rayudu", "Faf du Plessis", "Suryakumar Yadav",
        "Hardik Pandya", "Krunal Pandya", "Rishabh Pant", "Sanju Samson", "Jos Buttler",
        "Kieron Pollard",
    ]
    expected_players = [
        "RG Sharma", "V Kohli", "S Dhawan", "KL Rahul", "MS Dhoni",
        "SK Raina", "DA Warner", "AB de Villiers", "CH Gayle", "SR Watson",
        "AM Rahane", "AT Rayudu", "F du Plessis", "SA Yadav",
        "HH Pandya", "KH Pandya", "RR Pant", "SV Samson", "JC Buttler",
        "KA Pollard",
    ]
    for name, canonical in zip(player_aliases, expected_players):
        q = f"How many runs has {name} scored in IPL?"
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="player_runs", metric="batter_runs",
            entity=canonical, competition="Indian Premier League",
        )); idx += 1

    for name, canonical in zip(player_aliases[:10], expected_players[:10]):
        q = f"How many matches has {name} played in IPL?"
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="player_matches", metric="matches_played",
            entity=canonical, competition="Indian Premier League",
        )); idx += 1

    for name, canonical in zip(player_aliases[10:], expected_players[10:]):
        q = f"How many wickets has {name} taken in SA20?"
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="player_wickets", metric="bowler_wickets",
            entity=canonical, competition="SA20",
        )); idx += 1

    ordinals = ["first", "second", "third", "fourth", "fifth", "6th", "7th", "8th", "9th", "10th"]
    for ordinal in ordinals:
        q = f"Who is the {ordinal} highest run scorer in IPL?"
        positions = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        position = positions[ordinal] if ordinal in positions else int(ordinal[:-2])
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="rank_players", metric="batter_runs",
            competition="Indian Premier League", rank=position,
        )); idx += 1
    for ordinal in ordinals:
        q = f"Who is the {ordinal} highest wicket taker in SA20?"
        positions = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        position = positions[ordinal] if ordinal in positions else int(ordinal[:-2])
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="rank_players", metric="bowler_wickets",
            competition="SA20", rank=position,
        )); idx += 1

    for n in [3, 5, 7, 10, 4]:
        q = f"List the top {n} run scorers in IPL."
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="rank_players", metric="batter_runs",
            competition="Indian Premier League", rank=1, limit=n,
        )); idx += 1
    for n in [3, 5, 7, 10, 4]:
        q = f"Show the top {n} wicket takers in SA20."
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="rank_players", metric="bowler_wickets",
            competition="SA20", rank=1, limit=n,
        )); idx += 1

    for q, op, metric in [
        ("How many teams are there in IPL?", "team_count", "distinct_team_names"),
        ("Count the teams in the Indian Premier League.", "team_count", "distinct_team_names"),
        ("What is the number of franchises in IPL?", "team_count", "distinct_team_names"),
        ("List all team names in IPL.", "team_list", "team_names"),
        ("Tell me the names of all teams in the Indian Premier League.", "team_list", "team_names"),
        ("Show all distinct franchises in IPL.", "team_list", "team_names"),
        ("How many matches are in IPL?", "match_count", "matches"),
        ("What is the total number of matches in SA20?", "match_count", "matches"),
        ("Which team won the most matches in IPL?", "team_wins", "wins"),
        ("Which team has the most wins in SA20?", "team_wins", "wins"),
        ("Which tournaments are represented in the imported dataset?", "competition_list", "match_count_by_competition"),
        ("List the competitions in the dataset with their match counts.", "competition_list", "match_count_by_competition"),
    ]:
        q_comp = "Indian Premier League" if "IPL" in q or "Indian Premier League" in q else ("SA20" if "SA20" in q else None)
        exp = {"route": "sql", "operation": op, "metric": metric}
        if q_comp:
            exp["competition"] = q_comp
        add(cases, f"SQL-{idx:03d}", "sql", q, exp); idx += 1

    # Additional coverage to reach the 100-case SQL suite.
    extra_sql = [
        ("How many distinct teams are there in SA20?", "team_count", "distinct_team_names", "SA20"),
        ("List every team that appears in SA20.", "team_list", "team_names", "SA20"),
        ("How many matches are there in the IPL dataset?", "match_count", "matches", "Indian Premier League"),
        ("How many SA20 matches are recorded?", "match_count", "matches", "SA20"),
        ("Who won the most IPL matches?", "team_wins", "wins", "Indian Premier League"),
        ("Which side has won the most games in SA20?", "team_wins", "wins", "SA20"),
        ("Who is the highest run scorer in SA20?", "rank_players", "batter_runs", "SA20"),
        ("Who has taken the most wickets in IPL?", "rank_players", "bowler_wickets", "Indian Premier League"),
        ("Who has the best economy rate in SA20?", "rank_players", "economy_rate", "SA20"),
        ("Who has the highest strike rate in IPL?", "rank_players", "strike_rate", "Indian Premier League"),
        ("How many runs has Rohit Sharma scored in the Indian Premier League?", "player_runs", "batter_runs", "Indian Premier League"),
        ("How many wickets has Virat Kohli taken in IPL?", "player_wickets", "bowler_wickets", "Indian Premier League"),
        ("Show the competitions and number of matches for each.", "competition_list", "match_count_by_competition", None),
    ]
    for q, op, metric, comp in extra_sql:
        exp = {"route": "sql", "operation": op, "metric": metric}
        if comp:
            exp["competition"] = comp
        if op == "rank_players":
            exp["rank"] = 1
            exp["sort_direction"] = "asc" if metric == "economy_rate" else "desc"
        if op in {"player_runs", "player_wickets"}:
            canonical = "RG Sharma" if "Rohit" in q else "V Kohli"
            exp["entity"] = canonical
        add(cases, f"SQL-{idx:03d}", "sql", q, exp); idx += 1

    for name, canonical in zip(player_aliases[:5], expected_players[:5]):
        q = f"Which team does {name} represent in IPL?"
        add(cases, f"SQL-{idx:03d}", "sql", q, expected(
            route="sql", operation="player_teams", metric="team_appearances",
            entity=canonical, competition="Indian Premier League",
        )); idx += 1

    # SQL category must contain exactly 100 cases.
    assert idx == 101, f"Expected 100 SQL cases; got {idx - 1}"

    # ------------------------------------------------------------------
    # 70 document/rules retrieval questions
    # ------------------------------------------------------------------
    rag_questions = [
        "What are the rules for a wide ball?",
        "How is a wide ball judged in ODI?",
        "Explain the Wide ball playing conditions.",
        "When should an umpire call a wide ball?",
        "What happens when a wide ball is revoked?",
        "What is the penalty for a wide ball?",
        "Can a batter be dismissed from a wide ball?",
        "Does a wide ball count as a valid delivery?",
        "What is the difference between a wide and a no-ball?",
        "Which clause governs judging a Wide?",
        "What are the rules regarding a no-ball?",
        "How is a no-ball called in ODI?",
        "Explain the no-ball playing conditions.",
        "What is the penalty for a no-ball?",
        "Does a no-ball count in the over?",
        "What happens after a no-ball is called?",
        "Which infringements result in a no-ball?",
        "How are runs from a no-ball scored?",
        "Can a no-ball override a wide?",
        "What is the rule for a front-foot no-ball?",
        "What does an appeal mean in cricket?",
        "What are the rules for appeals in ODI?",
        "When must an appeal be made?",
        "Who answers an appeal at the striker's end?",
        "What does the appeal 'How's that?' mean?",
        "What does How's that mean in cricket?",
        "How do umpires answer appeals?",
        "What is the timing of an appeal?",
        "What is an appeal for dismissal?",
        "Explain the appeal procedure in T20.",
        "What is LBW in cricket?",
        "How is a batter given out LBW?",
        "Explain the LBW playing conditions in ODI.",
        "What must happen for an LBW decision?",
        "What are the LBW criteria?",
        "How does DRS review an LBW decision?",
        "Which clause defines out LBW?",
        "What is the impact requirement for LBW?",
        "When is a batter not out LBW?",
        "Explain the leg before wicket dismissal.",
        "What is the Decision Review System (DRS)?",
        "How many reviews are allowed under the playing conditions?",
        "What are the third umpire review procedures?",
        "Explain the DRS playing conditions in T20.",
        "How does an umpire review work?",
        "What is a free hit after a no-ball?",
        "Which dismissals are permitted on a free hit?",
        "What happens on the next free-hit delivery?",
        "Explain free-hit playing conditions.",
        "Can fielders change position before a free hit?",
        "What are the powerplay rules in ODI?",
        "Explain powerplay fielding restrictions in T20.",
        "How many fielders may be outside the circle during a powerplay?",
        "What are the powerplay overs?",
        "Which clauses regulate powerplay restrictions?",
        "How many scheduled overs are there per side in T20?",
        "What is the standard number of overs in ODI?",
        "How many overs are allocated to each side in a T20I?",
        "What is the innings overs limit in a one-day international?",
        "Explain the maximum overs per side in ODI and T20.",
        "What is the rule for a timed-out dismissal?",
        "How is a batter given out obstructing the field?",
        "What is the rule for a retired-out dismissal?",
        "Which dismissals are allowed when a batter is run out?",
        "What is a run out under the playing conditions?",
        "When is a batter out stumped?",
        "What is the rule for hit wicket?",
        "How is a caught and bowled dismissal recorded?",
        "What does retired hurt mean in the playing conditions?",
        "What is the Super Over procedure?",
    ]
    assert len(rag_questions) == 70
    for q in rag_questions:
        add(cases, f"RAG-{len([c for c in cases if c['category']=='rag'])+1:03d}", "rag", q, expected(
            route="rag", operation="document_question",
        ))

    # ------------------------------------------------------------------
    # 20 glossary/scorecard terminology questions (from JSON metadata)
    # ------------------------------------------------------------------
    terminology_questions = [
        "What does R mean in batting figures?",
        "What does R mean in bowling figures?",
        "What does B mean in batting figures?",
        "What does B mean in extras?",
        "What does 4s mean on a scorecard?",
        "What does 6s mean on a scorecard?",
        "What does SR mean in batting figures?",
        "What does O mean in bowling figures?",
        "What does M mean in bowling figures?",
        "What does W mean in bowling figures?",
        "What does Econ mean in bowling figures?",
        "What does Avg mean on a cricket scorecard?",
        "What does BBI mean in bowling figures?",
        "What does DNB mean in a scorecard?",
        "What does NO mean in batting figures?",
        "What does Wd mean in extras?",
        "What does NB mean in extras?",
        "What does LB mean in extras?",
        "What does c mean in a dismissal entry?",
        "What does st mean in a dismissal entry?",
    ]
    assert len(terminology_questions) == 20
    for q in terminology_questions:
        add(cases, f"TERM-{len([c for c in cases if c['category']=='terminology'])+1:03d}", "terminology", q, expected(
            route="general", operation="concept_question",
        ))

    # ------------------------------------------------------------------
    # 40 multi-turn follow-up questions
    # ------------------------------------------------------------------
    followups: list[tuple[str, str, list[dict], dict]] = []

    run_prev = previous_context("Who scored the most runs in IPL?", [{"player_name": "V Kohli", "total_runs": 9346}])
    for q in ["Who is second highest?", "Who came second?", "Who is the 2nd highest?", "What about the second position?", "Who is ranked second?"]:
        followups.append((q, "followup", run_prev, expected(route="sql", operation="rank_players", metric="batter_runs", competition="Indian Premier League", rank=2)))

    wicket_prev = previous_context("Who is the highest wicket taker in IPL?", [{"player_name": "YS Chahal", "total_wickets": 233}])
    for q in ["Who is the highest in SA20?", "What about SA20?", "And in SA20?", "Who leads SA20?", "Switch the competition to SA20."]:
        followups.append((q, "followup", wicket_prev, expected(route="sql", operation="rank_players", metric="bowler_wickets", competition="SA20", rank=1)))

    scorer_prev = previous_context("Who scored the most runs in IPL?", [{"player_name": "V Kohli", "total_runs": 9346}])
    for q in ["Which team does he play for?", "Which franchise does he represent?", "Where does he play?", "Which team does that player belong to?", "Which club does he represent?"]:
        followups.append((q, "followup", scorer_prev, expected(route="sql", operation="player_teams", metric="team_appearances", entity="V Kohli", competition="Indian Premier League")))

    for q in ["How many matches has he played?", "How many games has he appeared in?", "How many matches did that player play?", "How many appearances does he have?", "Count his matches."]:
        followups.append((q, "followup", scorer_prev, expected(route="sql", operation="player_matches", metric="matches_played", entity="V Kohli", competition="Indian Premier League")))

    player_prev = previous_context("How many runs has Rohit Sharma scored in IPL?", [{"total_runs": 7331}])
    for q, op, metric in [
        ("And wickets?", "player_wickets", "bowler_wickets"),
        ("What about his wickets?", "player_wickets", "bowler_wickets"),
        ("What is his strike rate?", "player_strike_rate", "strike_rate"),
        ("What about his batting strike rate?", "player_strike_rate", "strike_rate"),
        ("And his total runs?", "player_runs", "batter_runs"),
    ]:
        followups.append((q, "followup", player_prev, expected(route="sql", operation=op, metric=metric, entity="RG Sharma", competition="Indian Premier League")))

    rules_prev = previous_context("What are the rules regarding a no-ball in ODI?", [])
    for q in ["Is it the same in T20?", "Is it the same as T20?", "Do the rules match in T20?", "Are those provisions the same in T20?", "How does T20 compare?"]:
        followups.append((q, "followup", rules_prev, expected(route="rag", operation="document_question")))

    team_count_prev = previous_context("How many teams are there in IPL?", [{"team_count": 19}])
    for q in ["List them all.", "Show all of them.", "Tell me all those team names.", "Can you name these teams?", "Give me the complete list."]:
        followups.append((q, "followup", team_count_prev, expected(route="sql", operation="team_list", metric="team_names", competition="Indian Premier League")))

    top_prev = previous_context("List the top 3 run scorers in IPL.", [{"player_name": "V Kohli"}])
    for q in ["Top 5 instead.", "Show the top 7.", "List top 10 instead.", "Give me the first 4.", "Make it top 6."]:
        import re
        token_match = re.search(r"\b(\d{1,2})\b", q)
        token = token_match.group(1) if token_match else None
        if token is None:
            word = next((w for w in q.lower().replace(".", "").split() if w in {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}), "1")
            limit = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}.get(word, 1)
        else:
            limit = int(token)
        followups.append((q, "followup", top_prev, expected(route="sql", operation="rank_players", metric="batter_runs", competition="Indian Premier League", rank=1, limit=limit)))

    assert len(followups) == 40
    for n, (q, category, history, exp) in enumerate(followups, start=1):
        add(cases, f"FOLLOW-{n:03d}", category, q, exp, history=history)

    # ------------------------------------------------------------------
    # 20 ambiguity/context cases: the planner must clarify, not guess.
    # ------------------------------------------------------------------
    ambiguity_questions = [
        "Who is the highest in IPL?",
        "Who is the best in SA20?",
        "Who is ranked first?",
        "Which is the top player?",
        "Who is the best player in cricket?",
        "How many runs did Rahul score?",
        "How many wickets did Sharma take?",
        "What is the total runs for Gill?",
        "How many matches has the player appeared in?",
        "How many runs has that batter scored?",
        "How many matches has he played?",
        "Which team does she play for?",
        "What are his runs?",
        "How many wickets have they taken?",
        "Which team does that player represent?",
        "What is the second highest?",
        "Who is the second-best?",
        "Which metric is the leader in SA20?",
        "Who topped the tournament?",
        "What is the player's ranking?",
    ]
    assert len(ambiguity_questions) == 20
    for n, q in enumerate(ambiguity_questions, start=1):
        add(cases, f"AMB-{n:03d}", "ambiguity", q, expected(
            route="general", operation="clarification",
        ))

    assert len(cases) == 250, len(cases)
    payload = {
        "schema_version": 1,
        "benchmark_name": "Cricket AI Query Planning Benchmark",
        "case_count": len(cases),
        "distribution": {
            "sql": 100,
            "rag": 70,
            "terminology": 20,
            "followup": 40,
            "ambiguity": 20,
        },
        "scope_note": (
            "This offline benchmark evaluates route/operation/slot extraction and follow-up state. "
            "It does not claim SQL result accuracy, vector recall or LLM answer quality; those are "
            "separate integration evaluation stages."
        ),
        "cases": cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    build()
