#!/usr/bin/env python3
"""Evaluate the LLM tool planner against facts sampled from the live catalogue.

The prompts live only in this evaluation harness.  Runtime code receives no
question-specific routes or answers from this file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.query.tool_planner import build_tool_plan
from backend.services import dataset_store, nl2sql


def _sample_cases() -> list[dict]:
    """Derive evaluation fixtures from imported records, not hand-coded answers."""
    cases: list[dict] = []
    rows, _ = dataset_store.execute_query(
        """SELECT competition, season, team1, team2, winner
           FROM matches WHERE winner IS NOT NULL
           ORDER BY match_date DESC LIMIT 1""",
        "all",
    )
    if rows:
        item = rows[0]
        cases.append({
            "kind": "head_to_head",
            "question": f"Who won {item['team1']} versus {item['team2']} in {item['competition']} {item['season']}?",
            "expected": {"winner": item["winner"]},
        })
    rows, _ = dataset_store.execute_query(
        """SELECT competition, season, event_match_number, winner
           FROM matches WHERE event_match_number IS NOT NULL AND winner IS NOT NULL
           ORDER BY match_date DESC LIMIT 1""",
        "all",
    )
    if rows:
        item = rows[0]
        cases.append({
            "kind": "fixture_number",
            "question": f"Which team won match {item['event_match_number']} in {item['competition']} {item['season']}?",
            "expected": {"winner": item["winner"]},
        })
    rows, _ = dataset_store.execute_query(
        """SELECT competition, season, event_stage, winner
           FROM matches WHERE event_stage IS NOT NULL AND winner IS NOT NULL
           ORDER BY match_date DESC LIMIT 1""",
        "all",
    )
    if rows:
        item = rows[0]
        cases.append({
            "kind": "event_stage",
            "question": f"Who won the {item['event_stage']} in {item['competition']} {item['season']}?",
            "expected": {"winner": item["winner"]},
        })
    return cases


def main() -> int:
    results: list[dict] = []
    for case in _sample_cases():
        plan = build_tool_plan(
            case["question"], history=[], dataset_scope="all", has_tables=True, has_documents=True
        )
        result: dict = {"case": case, "plan": plan.to_dict() if plan else None, "passed": False}
        if plan and plan.tool_action == "sql" and plan.planner_sql:
            try:
                sql_result = nl2sql.run_nl2sql(
                    case["question"], dataset_scope="all", query_plan=plan.to_dict(),
                    sql_override=plan.planner_sql,
                )
                result["rows"] = sql_result["rows"]
                result["passed"] = any(
                    row.get("winner") == case["expected"]["winner"] for row in sql_result["rows"]
                )
            except Exception as exc:
                result["error"] = str(exc)
        results.append(result)
    print(json.dumps({"total": len(results), "passed": sum(item["passed"] for item in results), "results": results}, indent=2, default=str))
    return 0 if results and all(item["passed"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
