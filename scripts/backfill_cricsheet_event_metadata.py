#!/usr/bin/env python3
"""Backfill Cricsheet event metadata from locally archived source ZIPs.

Dry-run is the default.  ``--apply`` only adds/updates event metadata columns;
it never deletes datasets, match rows, conversations or source archives.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import db
from backend.config import settings
from backend.domains.cricket.ingest_cricsheet import parse_zip_to_frames


def _archives() -> list[dict]:
    return [
        item for item in db.list_datasets()
        if item.get("source_type") == "cricsheet_zip" and item.get("source_path")
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write metadata to the local DuckDB catalogue")
    parser.add_argument("--dataset-id", help="backfill only one dataset ID")
    args = parser.parse_args()

    datasets = _archives()
    if args.dataset_id:
        datasets = [item for item in datasets if item.get("dataset_id") == args.dataset_id]
    if not datasets:
        print("No eligible locally archived Cricsheet datasets found.")
        return 0

    for item in datasets:
        source = Path(str(item["source_path"]))
        if not source.is_file():
            print(f"SKIP {item['dataset_name']}: archive missing at {source}")
            continue
        matches, _ = parse_zip_to_frames(source)
        available = [name for name in ("event_match_number", "event_stage", "event_json") if name in matches]
        print(f"{'APPLY' if args.apply else 'DRY RUN'} {item['dataset_name']}: {len(matches)} matches; fields={available}")
        if not args.apply:
            continue
        con = duckdb.connect(str(settings.cricket_db), config={"enable_external_access": "false"})
        try:
            con.begin()
            existing = {row[0].lower() for row in con.execute("DESCRIBE matches_all").fetchall()}
            for name, sql_type in (
                ("event_match_number", "VARCHAR"),
                ("event_stage", "VARCHAR"),
                ("event_json", "VARCHAR"),
            ):
                if name not in existing:
                    con.execute(f"ALTER TABLE matches_all ADD COLUMN {name} {sql_type}")
            update_frame = matches[["match_id", "event_match_number", "event_stage", "event_json"]].copy()
            update_frame["match_id"] = update_frame["match_id"].astype(str)
            con.register("_event_metadata", update_frame)
            con.execute(
                """UPDATE matches_all AS target SET
                    event_match_number = source.event_match_number,
                    event_stage = source.event_stage,
                    event_json = source.event_json
                   FROM _event_metadata AS source
                   WHERE target.dataset_id = ? AND target.match_id = source.match_id""",
                [item["dataset_id"]],
            )
            con.unregister("_event_metadata")
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
