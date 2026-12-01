#!/usr/bin/env python3
"""Print all unified log records for one request ID, across rotated files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"


def read_records() -> list[dict[str, Any]]:
    paths = [path for path in LOG_DIR.glob("cricket-ai.log*") if path.is_file()]
    records: list[dict[str, Any]] = []
    for path in paths:
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict):
                        item["_file"] = path.name
                        item["_line"] = line_number
                        records.append(item)
        except OSError:
            continue
    records.sort(key=lambda item: str(item.get("timestamp") or ""))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_id", nargs="?", help="Request UUID to inspect")
    parser.add_argument("--latest", action="store_true", help="Show the latest request in the logs")
    args = parser.parse_args()

    records = read_records()
    if args.latest:
        selected = next((item.get("request_id") for item in reversed(records) if item.get("request_id")), None)
    else:
        selected = args.request_id
    if not selected:
        parser.error("provide a request_id or use --latest")
    matches = [item for item in records if item.get("request_id") == selected]
    if not matches:
        print(f"No records found for request_id={selected}")
        return 1

    print(f"Request trace: {selected} ({len(matches)} events)\n")
    for item in matches:
        timestamp = item.get("timestamp", "")
        level = item.get("level", "")
        logger = item.get("logger", "")
        event = item.get("event", "")
        print(f"{timestamp} {level:8} {event:30} {logger}")
        for key in (
            "conversation_id", "mode", "route", "operation", "competition", "format",
            "dataset_scope", "elapsed_ms", "elapsed_seconds", "rows", "sql_rows",
            "source_count", "rag_sources", "status", "reason", "answer_validation",
            "warnings", "error", "sql_preview", "source_sections", "answer_preview",
        ):
            if key in item:
                value = item[key]
                rendered = json.dumps(value, ensure_ascii=False, default=str)
                if len(rendered) > 1600:
                    rendered = rendered[:1597] + "..."
                print(f"  {key}: {rendered}")
        if item.get("exception"):
            print(f"  exception: {item['exception']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
