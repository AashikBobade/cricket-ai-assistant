#!/usr/bin/env python3
"""Import local Cricsheet People Register CSV snapshots with provenance."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.entities.identity_registry import (
    CRICSHEET_REGISTER_LICENSE,
    CRICSHEET_REGISTER_URL,
    import_people_registry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("people_csv", type=Path, help="Downloaded Cricsheet people.csv")
    parser.add_argument("names_csv", type=Path, help="Downloaded Cricsheet names.csv")
    parser.add_argument("--source-url", default=CRICSHEET_REGISTER_URL)
    parser.add_argument("--source-license", default=CRICSHEET_REGISTER_LICENSE)
    parser.add_argument("--retrieved-at", help="ISO-8601 retrieval timestamp; defaults to import time")
    args = parser.parse_args()

    result = import_people_registry(
        args.people_csv,
        args.names_csv,
        source_url=args.source_url,
        source_license=args.source_license,
        retrieved_at=args.retrieved_at,
    )
    if result["already_imported"]:
        print(f"People Register already imported: {result['snapshot_id']}")
    else:
        print(
            f"Imported People Register {result['snapshot_id']}: "
            f"{result['people_count']:,} people and {result['alias_count']:,} aliases."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
