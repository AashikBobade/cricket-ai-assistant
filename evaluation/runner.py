"""Deterministic offline evaluation for Cricket AI query planning.

This stage does not call Ollama, DuckDB or Qdrant. It evaluates the shared
intent parser, entity resolution from the static evaluation aliases, and
conversation-state merging. Live SQL and RAG evaluations are separate stages.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.query.planner import build_query_plan  # noqa: E402

BENCHMARK = ROOT / "evaluation" / "datasets" / "benchmark_250.json"
REPORT_DIR = ROOT / "evaluation" / "reports"
COMPETITIONS = ["Indian Premier League", "SA20"]


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    plan = build_query_plan(
        case["question"],
        history=case.get("history"),
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=COMPETITIONS,
        allow_dynamic_player_lookup=False,
    ).to_dict()
    expected = case["expected"]
    mismatches = {
        key: {"expected": value, "actual": plan.get(key)}
        for key, value in expected.items()
        if plan.get(key) != value
    }
    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "passed": not mismatches,
        "mismatches": mismatches,
        "actual_plan": plan,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic Cricket AI query-planning evaluation")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--fail-below", type=float, default=0.0,
                        help="Optional minimum overall exact-case accuracy from 0 to 1")
    args = parser.parse_args()

    data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    results = [evaluate_case(case) for case in cases]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_category[result["category"]].append(result)

    passed = sum(1 for result in results if result["passed"])
    total = len(results)
    accuracy = passed / total if total else 0.0
    category_summary = {
        category: {
            "passed": sum(1 for item in items if item["passed"]),
            "total": len(items),
            "accuracy": round(sum(1 for item in items if item["passed"]) / len(items), 4),
        }
        for category, items in sorted(by_category.items())
    }
    report = {
        "benchmark": data.get("benchmark_name"),
        "schema_version": data.get("schema_version"),
        "stage": "deterministic_query_planning",
        "llm_calls": 0,
        "live_database_calls": 0,
        "passed": passed,
        "total": total,
        "accuracy": round(accuracy, 4),
        "categories": category_summary,
        "failures": [item for item in results if not item["passed"]],
        "scope_note": data.get("scope_note"),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "latest_plan_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Cricket AI — Query Planning Evaluation",
        "",
        f"- **Result:** {passed}/{total} ({accuracy:.1%})",
        "- **LLM calls:** 0",
        "- **Live DuckDB/Qdrant calls:** 0",
        "- **Stage:** Deterministic query planning, alias resolution and follow-up state",
        "",
        "## By category",
        "",
        "| Category | Passed | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for category, item in category_summary.items():
        lines.append(f"| {category} | {item['passed']} | {item['total']} | {item['accuracy']:.1%} |")
    lines.extend(["", "## Failures", ""])
    if not report["failures"]:
        lines.append("No failures.")
    for failure in report["failures"]:
        lines.extend([
            f"### {failure['id']} — {failure['category']}",
            f"**Question:** {failure['question']}",
            "",
            "```json",
            json.dumps(failure["mismatches"], ensure_ascii=False, indent=2),
            "```",
            "",
        ])
    (REPORT_DIR / "latest_plan_eval.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Query planning: {passed}/{total} ({accuracy:.1%})")
    for category, item in category_summary.items():
        print(f"  {category:14s} {item['passed']:3d}/{item['total']:<3d} {item['accuracy']:.1%}")
    print(f"Report: {REPORT_DIR / 'latest_plan_eval.md'}")
    print(f"JSON:   {REPORT_DIR / 'latest_plan_eval.json'}")
    return 1 if args.fail_below and accuracy < args.fail_below else 0


if __name__ == "__main__":
    raise SystemExit(main())
