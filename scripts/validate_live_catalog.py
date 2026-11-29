#!/usr/bin/env python3
"""Read-only integration checks for the live Cricket AI DuckDB catalog.

This script attaches the existing project database read-only to an in-memory
DuckDB connection, creates only in-memory views, compiles representative v1.4
query plans, and runs them against imported data. It never writes to the source
DuckDB or changes datasets, documents, Qdrant, or Ollama state.

Run from the repository root:
    source .venv/bin/activate
    python scripts/validate_live_catalog.py

Optional:
    python scripts/validate_live_catalog.py --db-path data/cricket/cricket_catalog.duckdb
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import duckdb
except ImportError as exc:  # pragma: no cover - dependency is supplied by project venv
    raise SystemExit(
        "DuckDB is required. Activate the project's .venv before running this script."
    ) from exc

from backend.config import settings  # noqa: E402
from backend.entities.resolver import extract_alias, load_aliases, normalize_key  # noqa: E402
from backend.query.compiler import compile_query_plan  # noqa: E402
from backend.query.planner import build_query_plan  # noqa: E402


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _fetch_dicts(con: Any, sql: str) -> list[dict[str, Any]]:
    cursor = con.execute(sql)
    names = [column[0] for column in (cursor.description or [])]
    return [
        {name: _json_safe(value) for name, value in zip(names, row)}
        for row in cursor.fetchall()
    ]


def _query_case(
    con: Any,
    question: str,
    competitions: list[str],
) -> dict[str, Any]:
    plan = build_query_plan(
        question,
        has_documents=False,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=competitions,
        allow_dynamic_player_lookup=False,
    )
    if plan.route != "sql":
        raise RuntimeError(
            f"Planner did not classify as SQL (route={plan.route}, operation={plan.operation})"
        )
    sql = compile_query_plan(plan.to_dict())
    if not sql:
        raise RuntimeError(f"No SQL generated for operation={plan.operation}")
    rows = _fetch_dicts(con, sql)
    return {
        "question": question,
        "operation": plan.operation,
        "competition": plan.competition,
        "entity": plan.entity,
        "sql": sql,
        "row_count": len(rows),
        "rows": rows[:20],
    }


def _record_query_case(
    con: Any,
    question: str,
    competitions: list[str],
    cases: list[dict[str, Any]],
    failures: list[str],
) -> dict[str, Any] | None:
    """Run one live query independently so a single planner miss doesn't hide later checks."""
    try:
        result = _query_case(con, question, competitions)
    except Exception as exc:
        message = f"{question!r}: {type(exc).__name__}: {exc}"
        failures.append(message)
        cases.append({"question": question, "passed": False, "error": message})
        return None
    cases.append(result)
    return result


def _choose_observed_player(con: Any) -> str | None:
    rows = con.execute(
        """SELECT DISTINCT batter FROM deliveries
           WHERE batter IS NOT NULL AND TRIM(CAST(batter AS VARCHAR)) <> ''
           ORDER BY batter LIMIT 1000"""
    ).fetchall()
    for (label,) in rows:
        canonical = extract_alias(str(label), "players")
        if canonical:
            return canonical
    return None


def run(db_path: Path) -> int:
    db_path = db_path.expanduser().resolve()
    if not db_path.is_file():
        print(f"ERROR: DuckDB catalog not found: {db_path}", file=sys.stderr)
        print("Check .env DATA_DIR and the database path, then retry.", file=sys.stderr)
        return 2

    before_hash = _sha256(db_path)
    con = duckdb.connect(":memory:")
    cases: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    warnings: list[str] = []
    metadata: dict[str, Any] = {"database_path": str(db_path)}

    try:
        # Read the actual on-disk catalog through a READ_ONLY attachment. All
        # convenience views below are created only in this in-memory connection.
        con.execute(f"ATTACH {_sql_string(str(db_path))} AS live (READ_ONLY)")
        table_names = [
            row[0]
            for row in con.execute(
                """SELECT table_name FROM information_schema.tables
                   WHERE table_catalog='live' AND table_schema='main'
                   ORDER BY table_name"""
            ).fetchall()
        ]
        metadata["tables"] = table_names
        required = {"matches_all", "deliveries_all"}
        missing = sorted(required - {name.lower() for name in table_names})
        if missing:
            raise RuntimeError(
                "The live catalog is missing required table(s): " + ", ".join(missing)
            )

        con.execute(
            "CREATE TEMP VIEW matches AS SELECT * FROM live.main.matches_all"
        )
        con.execute(
            "CREATE TEMP VIEW deliveries AS SELECT * FROM live.main.deliveries_all"
        )

        metadata["match_rows"] = int(con.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
        metadata["delivery_rows"] = int(con.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0])
        competitions = [
            str(row[0])
            for row in con.execute(
                """SELECT DISTINCT competition FROM matches
                   WHERE competition IS NOT NULL AND TRIM(CAST(competition AS VARCHAR)) <> ''
                   ORDER BY competition"""
            ).fetchall()
        ]
        metadata["competitions"] = competitions
        metadata["season_count"] = int(
            con.execute(
                "SELECT COUNT(DISTINCT season) FROM matches WHERE season IS NOT NULL"
            ).fetchone()[0]
        )

        if metadata["match_rows"] == 0 or metadata["delivery_rows"] == 0:
            raise RuntimeError(
                "The catalog tables exist, but one or both contain no imported rows. "
                "Import a Cricsheet dataset before integration testing."
            )

        # Detect IPL (or its canonical source label) from the actual import list.
        from backend.entities.resolver import resolve_competition
        ipl = resolve_competition("IPL", competitions)
        if ipl:
            metadata["ipl_competition_label"] = ipl
            # Count/list parity and live alias remapping.
            count_result = _record_query_case(
                con, "How many teams are there in IPL?", competitions, cases, failures
            )
            list_result = _record_query_case(
                con, "List all teams in IPL", competitions, cases, failures
            )
            count_value = (
                int(count_result["rows"][0]["team_count"] or 0)
                if count_result and count_result["rows"] else 0
            )
            listed = (
                [str(row["team"]) for row in list_result["rows"]]
                if list_result else []
            )
            parity = bool(count_result and list_result) and (
                count_value == len(listed) and len(listed) == len(set(listed))
            )
            checks.append({
                "name": "IPL canonical team count/list parity",
                "passed": parity,
                "team_count": count_value,
                "listed_count": len(listed),
            })
            if count_result and list_result and not parity:
                failures.append(
                    f"IPL team count/list mismatch: count={count_value}, list={len(listed)}"
                )
            if list_result and not listed:
                failures.append("IPL team list returned no teams despite IPL match data being present")

            # Confirm historical labels present in the real dataset are represented
            # by canonical franchise values in the compiled team-list output.
            raw_labels = {
                str(row[0])
                for row in con.execute(
                    """SELECT team FROM (
                           SELECT team1 AS team FROM matches WHERE competition ILIKE ?
                           UNION ALL SELECT team2 AS team FROM matches WHERE competition ILIKE ?
                       ) WHERE team IS NOT NULL""",
                    [ipl, ipl],
                ).fetchall()
            }
            team_registry = load_aliases().get("teams", {})
            remaps: list[dict[str, str]] = []
            for canonical, aliases in team_registry.items():
                alias_values = [canonical, *(aliases if isinstance(aliases, list) else [])]
                present_aliases = [
                    value for value in alias_values
                    if any(normalize_key(value) == normalize_key(raw) for raw in raw_labels)
                ]
                if len(present_aliases) > 1 or (present_aliases and present_aliases[0] != canonical):
                    if any(value != canonical for value in present_aliases):
                        remaps.append({"canonical": str(canonical), "observed_aliases": present_aliases})
                unexpected = [value for value in present_aliases if value != canonical and value in listed]
                if list_result and unexpected:
                    failures.append(
                        f"Historical IPL alias(es) leaked into canonical list for {canonical}: {unexpected}"
                    )
                if list_result and present_aliases and canonical not in listed:
                    failures.append(
                        f"Canonical IPL franchise missing from output: {canonical} (raw aliases: {present_aliases})"
                    )
            metadata["observed_franchise_remaps"] = remaps
            checks.append({
                "name": "Historical IPL aliases canonicalized",
                "passed": bool(list_result) and not any("alias" in item.lower() or "franchise missing" in item.lower() for item in failures),
                "remap_groups_observed": len(remaps),
            })
            # Competition-specific count must match a direct source-table count.
            match_count = _record_query_case(
                con, "How many matches were played in IPL?", competitions, cases, failures
            )
            direct_count = int(
                con.execute("SELECT COUNT(*) FROM matches WHERE competition ILIKE ?", [ipl]).fetchone()[0]
            )
            if match_count:
                compiled_count = int(match_count["rows"][0]["total_matches"] or 0) if match_count["rows"] else -1
                scope_ok = compiled_count == direct_count
                checks.append({
                    "name": "IPL exact competition filter",
                    "passed": scope_ok,
                    "compiled_count": compiled_count,
                    "direct_count": direct_count,
                })
                if not scope_ok:
                    failures.append(
                        f"IPL competition filter mismatch: compiled={compiled_count}, direct={direct_count}"
                    )
            else:
                checks.append({
                    "name": "IPL exact competition filter",
                    "passed": False,
                    "compiled_count": None,
                    "direct_count": direct_count,
                })

            # Ranking queries validate real aggregation and ordinal LIMIT/OFFSET SQL.
            for question in (
                "Who scored the most runs in IPL?",
                "Who scored the 2nd highest runs in IPL?",
                "Who is the highest wicket taker in IPL?",
            ):
                result = _record_query_case(con, question, competitions, cases, failures)
                if result is not None and not result["rows"]:
                    failures.append(f"Ranking query returned no row: {question}")

            # Exercise player-specific query paths using a name actually present in
            # the imported scorecard data and covered by the checked-in alias map.
            player = _choose_observed_player(con)
            if player:
                for question in (
                    f"How many runs has {player} scored in IPL?",
                    f"How many matches has {player} played in IPL?",
                    f"Which team did {player} represent in IPL?",
                ):
                    result = _record_query_case(con, question, competitions, cases, failures)
                    if result is not None and result["row_count"] == 0:
                        warnings.append(
                            f"Player query returned no grouped rows for observed player {player!r}: {question}"
                        )
                metadata["sample_player_used"] = player
            else:
                warnings.append(
                    "No observed batter label matched the static player alias registry; "
                    "player-specific live checks were skipped."
                )
        else:
            warnings.append(
                "No IPL competition is present in this catalog; IPL franchise checks were skipped."
            )

        # Always check that the compiler can list the competitions actually loaded.
        comp_plan = build_query_plan(
            "List all competitions in the imported dataset",
            has_documents=False,
            has_tables=True,
            use_llm_fallback=False,
            available_competitions=competitions,
            allow_dynamic_player_lookup=False,
        )
        comp_sql = compile_query_plan(comp_plan.to_dict())
        if comp_plan.operation != "competition_list" or not comp_sql:
            failures.append("Competition-list plan did not compile deterministically")
        else:
            comp_rows = _fetch_dicts(con, comp_sql)
            returned = {str(row["competition"]) for row in comp_rows}
            missing_comps = set(competitions) - returned
            passed = not missing_comps
            checks.append({
                "name": "Imported competition inventory",
                "passed": passed,
                "expected_competitions": len(competitions),
                "returned_competitions": len(returned),
            })
            if not passed:
                failures.append(f"Competition inventory omitted: {sorted(missing_comps)}")
            cases.append({
                "question": "List all competitions in the imported dataset",
                "operation": comp_plan.operation,
                "sql": comp_sql,
                "row_count": len(comp_rows),
                "rows": comp_rows[:30],
            })

    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
    finally:
        con.close()

    after_hash = _sha256(db_path)
    unchanged = before_hash == after_hash
    checks.append({
        "name": "Source DuckDB file unchanged",
        "passed": unchanged,
        "sha256_before": before_hash,
        "sha256_after": after_hash,
    })
    if not unchanged:
        failures.append("Source DuckDB file hash changed during validation")

    report = {
        "stage": "live_duckdb_integration",
        "passed": not failures,
        "database": metadata,
        "checks": checks,
        "query_cases": cases,
        "warnings": warnings,
        "failures": failures,
        "safety": {
            "source_database_attached_read_only": True,
            "views_created_in_memory_only": True,
            "source_database_hash_unchanged": unchanged,
        },
    }
    report_dir = ROOT / "evaluation" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "live_catalog_integration.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nCricket AI — live DuckDB integration validation")
    print(f"Catalog: {db_path}")
    match_rows = metadata.get("match_rows")
    delivery_rows = metadata.get("delivery_rows")
    match_label = f"{match_rows:,}" if isinstance(match_rows, int) else "not checked"
    delivery_label = f"{delivery_rows:,}" if isinstance(delivery_rows, int) else "not checked"
    print(f"Matches: {match_label} | Deliveries: {delivery_label}")
    print(f"Competitions: {', '.join(metadata.get('competitions', [])) or 'not detected'}")
    print("\nChecks:")
    for check in checks:
        mark = "PASS" if check.get("passed") else "FAIL"
        details = ", ".join(
            f"{key}={value}" for key, value in check.items()
            if key not in {"name", "passed", "sha256_before", "sha256_after"}
        )
        print(f"  [{mark}] {check['name']}" + (f" ({details})" if details else ""))
    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")
    if failures:
        print("\nFailures:")
        for failure in failures:
            print(f"  - {failure}")
    passed_cases = sum(1 for item in cases if item.get("passed", True))
    print(f"\nQuery cases recorded: {len(cases)} ({passed_cases} compiled and executed; {len(cases) - passed_cases} failed)")
    print(f"Report: {report_path}")
    print("Source database unchanged:", "YES" if unchanged else "NO")
    print("Result:", "PASS" if not failures else "FAIL")
    return 0 if not failures else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path",
        type=Path,
        default=settings.cricket_db,
        help=f"Path to the live DuckDB file (default: {settings.cricket_db})",
    )
    args = parser.parse_args()
    return run(args.db_path)


if __name__ == "__main__":
    raise SystemExit(main())
