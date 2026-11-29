"""Evaluate retrieval recall/format isolation against the indexed rulebook corpus.

Requires the project's local services (Ollama, Qdrant) and uploaded/indexed documents.
It never mutates chats, datasets, SQLite metadata, source documents or vector points.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import db  # noqa: E402
from backend.cricket_formats import detect_requested_formats  # noqa: E402
from backend.services.retrieval import hybrid_search  # noqa: E402

BENCHMARK = ROOT / "evaluation" / "datasets" / "benchmark_250.json"
REPORT_DIR = ROOT / "evaluation" / "reports"


def _targets(question: str) -> list[str]:
    """Return evidence-section terms for retrieval assessment, not answer text."""
    q = re.sub(r"[^a-z0-9]+", " ", question.casefold()).strip()
    # Check multiword concepts before generic tokens such as "over". A Super Over
    # query is about Appendix F, not scheduled innings length.
    if "super over" in q:
        return ["appendix f super over procedure", "super over procedure"]
    if "retired hurt" in q or "retiring hurt" in q:
        # Use the actual ICC clause heading. "Retired hurt" is the user's cricket
        # wording; the source clause is titled "25.4 Batter retiring".
        return ["25.4 batter retiring", "retired not out"]
    if "wide" in q and "no ball" not in q:
        if "revok" in q:
            return ["22.3 revoking a call of wide"]
        if "penalty" in q:
            return ["22.6 penalty for a wide"]
        if "dismiss" in q or "out from" in q:
            return ["22.9 out from a wide"]
        if "valid" in q or "count" in q:
            return ["17.3 validity of balls"]
        if "call" in q or "umpire" in q:
            return ["22.1 judging a wide", "22.2 call and signal of wide"]
        return ["22.1 judging a wide", "22.2 call and signal of wide", "22.3 revoking a call of wide"]
    if "no ball" in q:
        if "penalty" in q:
            return ["penalty for a no ball"]
        if "runs" in q and ("score" in q or "scored" in q):
            return ["runs resulting from a no ball"]
        if "count" in q or "over" in q:
            return ["no ball not to count", "17.3 validity of balls"]
        if "override" in q or "over-ride" in q:
            return ["no ball to over ride wide"]
        if "front foot" in q:
            return ["21.5 fair delivery"]
        return ["call of no ball", "fair delivery", "no balls"]
    if "appeal" in q or "how s that" in q:
        if "timing" in q or "when must" in q:
            return ["31.3 timing of appeals"]
        if "who answers" in q or "answer" in q or "umpires answer" in q:
            return ["31.5 answering appeals"]
        return ["31 appeals", "31.3 timing of appeals", "31.5 answering appeals"]
    if "lbw" in q or "leg before wicket" in q:
        if "review" in q or "drs" in q:
            return ["3.4 review of lbw decisions", "36.1 out lbw"]
        return ["36.1 out lbw"]
    if "drs" in q or "third umpire" in q or "review system" in q:
        return ["review", "third umpire", "drs"]
    if "free hit" in q:
        return ["free hit"]
    if "powerplay" in q or "fielding restriction" in q or "outside the circle" in q:
        return ["powerplay", "fielding restrictions"]
    if "over" in q or "overs" in q:
        return ["length of innings", "scheduled overs", "overs per side", "innings length"]
    topic_terms = {
        "timed out": ["timed out"],
        "obstructing the field": ["obstructing the field"],
        "retired out": ["retired out"],
        "run out": ["run out"],
        "stumped": ["stumped"],
        "hit wicket": ["hit wicket"],
        "caught and bowled": ["caught"],
        "retired hurt": ["retired hurt"],
        "super over": ["super over"],
    }
    for phrase, targets in topic_terms.items():
        if phrase in q:
            return targets
    return []


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def _target_hit(hit: dict[str, Any], targets: list[str]) -> bool:
    haystack = _normalized(f"{hit.get('section', '')} {hit.get('content', '')[:1200]}")
    return any(_normalized(target) in haystack for target in targets)


def run(*, limit: int | None = None, top_k: int = 8) -> int:
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    cases = [case for case in benchmark["cases"] if case["category"] == "rag"]
    if limit:
        cases = cases[: max(1, limit)]

    results: list[dict[str, Any]] = []
    covered = 0
    recalled = 0
    isolation_failures = 0
    started = time.perf_counter()

    for index, case in enumerate(cases, start=1):
        question = case["question"]
        formats = detect_requested_formats(question) or [None]
        target_terms = _targets(question)
        format_results: list[dict[str, Any]] = []
        all_hits: list[dict[str, Any]] = []
        case_eligible = 0
        case_isolated = True

        for fmt in formats:
            eligible_docs = db.list_retrieval_documents(
                workspace_id="cricket", dataset_scope="all", format_scope=fmt
            )
            case_eligible += len(eligible_docs)
            hits = hybrid_search(
                "cricket", question, top_k=top_k,
                dataset_scope="all", format_scope=fmt,
            )
            allowed_scopes = {"ALL_FORMATS", fmt} if fmt else None
            if allowed_scopes and any(str(hit.get("format_scope") or "ALL_FORMATS").upper() not in allowed_scopes for hit in hits):
                case_isolated = False
                isolation_failures += 1
            target_found = any(_target_hit(hit, target_terms) for hit in hits) if target_terms else bool(hits)
            all_hits.extend(hits)
            format_results.append({
                "requested_format": fmt or "ALL_FORMATS",
                "eligible_documents": len(eligible_docs),
                "hits": len(hits),
                "target_found": target_found,
                "top_sections": [
                    {
                        "filename": hit.get("filename"),
                        "format_scope": hit.get("format_scope"),
                        "page": hit.get("page_number"),
                        "section": hit.get("section"),
                        # Keep a small excerpt so missed-target reports can be
                        # diagnosed without rerunning retrieval or opening logs.
                        "content_preview": str(hit.get("content") or "")[:500],
                    }
                    for hit in hits[:top_k]
                ],
            })

        is_covered = case_eligible > 0
        success = all(item["target_found"] for item in format_results) if is_covered else False
        if is_covered:
            covered += 1
            recalled += int(success)
        results.append({
            "id": case["id"],
            "question": question,
            "targets": target_terms,
            "covered_by_indexed_documents": is_covered,
            "top_k_recall": success if is_covered else None,
            "format_isolation": case_isolated,
            "formats": format_results,
        })
        if index % 10 == 0:
            print(f"RAG retrieval progress: {index}/{len(cases)}")

    report = {
        "stage": "live_rag_retrieval",
        "cases": len(cases),
        "covered_cases": covered,
        "uncovered_cases": len(cases) - covered,
        "retrieval_successes_on_covered_cases": recalled,
        "recall_at_k": round(recalled / covered, 4) if covered else None,
        "top_k": top_k,
        "format_isolation_failures": isolation_failures,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "results": results,
        "note": "Runs against the currently indexed user corpus; uncovered cases are not scored as retrieval failures.",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "latest_rag_eval.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"RAG retrieval: {recalled}/{covered} covered questions recalled at @{top_k}; "
        f"{len(cases)-covered} not covered by indexed docs; format isolation failures={isolation_failures}"
    )
    print(f"Report: {path}")
    return 1 if isolation_failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N RAG questions")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    raise SystemExit(run(limit=args.limit, top_k=args.top_k))
