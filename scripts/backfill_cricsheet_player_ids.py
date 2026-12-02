#!/usr/bin/env python3
"""Backfill stable Cricsheet person IDs and match filters from archived ZIPs.

Dry-run is the default.  Applying the backfill adds nullable columns and fills
them from the immutable source archives; it never deletes match rows or source
archives.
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

_COLUMNS = (
    ("batter_person_id", "VARCHAR"),
    ("bowler_person_id", "VARCHAR"),
    ("non_striker_person_id", "VARCHAR"),
    ("player_out_person_id", "VARCHAR"),
    ("match_type", "VARCHAR"),
    ("gender", "VARCHAR"),
    ("event_match_number", "VARCHAR"),
    ("event_stage", "VARCHAR"),
)
_KEYS = ("match_id", "innings_number", "over_number", "delivery_number")


def _archives() -> list[dict]:
    return [
        item for item in db.list_datasets()
        if item.get("source_type") == "cricsheet_zip" and item.get("source_path")
    ]


def _ensure_columns(con: duckdb.DuckDBPyConnection) -> None:
    existing = {str(row[0]).casefold() for row in con.execute("DESCRIBE deliveries_all").fetchall()}
    for name, sql_type in _COLUMNS:
        if name.casefold() not in existing:
            con.execute(f"ALTER TABLE deliveries_all ADD COLUMN {name} {sql_type}")


def _backfill_one(item: dict, apply: bool) -> None:
    source = Path(str(item["source_path"]))
    if not source.is_file():
        print(f"SKIP {item['dataset_name']}: archive missing at {source}")
        return
    _, deliveries = parse_zip_to_frames(source)
    available = [name for name, _ in _COLUMNS if name in deliveries]
    print(f"{'APPLY' if apply else 'DRY RUN'} {item['dataset_name']}: {len(deliveries):,} deliveries; fields={available}")
    if not apply:
        return
    update_frame = deliveries[[*_KEYS, *available]].copy()
    for key in _KEYS:
        update_frame[key] = update_frame[key].astype(str)
    con = duckdb.connect(str(settings.cricket_db), config={"enable_external_access": "false"})
    try:
        con.begin()
        _ensure_columns(con)
        con.register("_player_id_backfill", update_frame)
        assignments = ", ".join(f"{name} = source.{name}" for name in available)
        predicate = " AND ".join(f"CAST(target.{name} AS VARCHAR) = source.{name}" for name in _KEYS)
        con.execute(
            f"UPDATE deliveries_all AS target SET {assignments} "
            f"FROM _player_id_backfill AS source WHERE target.dataset_id = ? AND {predicate}",
            [item["dataset_id"]],
        )
        con.unregister("_player_id_backfill")
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write the derived IDs and filters")
    parser.add_argument("--dataset-id", help="backfill only one dataset ID")
    args = parser.parse_args()
    datasets = _archives()
    if args.dataset_id:
        datasets = [item for item in datasets if item.get("dataset_id") == args.dataset_id]
    if not datasets:
        print("No eligible locally archived Cricsheet datasets found.")
        return 0
    for item in datasets:
        _backfill_one(item, args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
