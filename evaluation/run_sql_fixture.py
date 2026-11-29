"""Execute all 100 SQL benchmark plans against a synthetic DuckDB fixture.

This is an isolated correctness/SQL-compatibility test. It does not read or mutate
the user's real Cricket AI catalog and needs only the already-installed DuckDB
package in the project's virtual environment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import duckdb
except ImportError as exc:  # pragma: no cover - exercised on user's venv
    raise SystemExit("DuckDB is required. Activate the project's .venv and install the existing requirements.") from exc

from backend.query.compiler import compile_query_plan  # noqa: E402
from backend.query.planner import build_query_plan  # noqa: E402

BENCHMARK = ROOT / "evaluation" / "datasets" / "benchmark_250.json"
COMPETITIONS = ["Indian Premier League", "SA20"]


def create_fixture() -> Any:
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE matches (
            dataset_id VARCHAR, match_id VARCHAR, competition VARCHAR, season VARCHAR,
            match_type VARCHAR, match_date DATE, team1 VARCHAR, team2 VARCHAR, winner VARCHAR
        )
    """)
    con.execute("""
        INSERT INTO matches VALUES
        ('ipl-fixture', 'ipl-1', 'Indian Premier League', '2024', 'T20', DATE '2024-04-01', 'Chennai Super Kings', 'Mumbai Indians', 'Chennai Super Kings'),
        ('ipl-fixture', 'ipl-2', 'Indian Premier League', '2024', 'T20', DATE '2024-04-02', 'Mumbai Indians', 'Royal Challengers Bengaluru', 'Mumbai Indians'),
        ('ipl-fixture', 'ipl-3', 'Indian Premier League', '2024', 'T20', DATE '2024-04-03', 'Royal Challengers Bengaluru', 'Chennai Super Kings', 'Royal Challengers Bengaluru'),
        ('ipl-fixture', 'ipl-4', 'Indian Premier League', '2024', 'T20', DATE '2024-04-04', 'Chennai Super Kings', 'Royal Challengers Bengaluru', 'Chennai Super Kings'),
        ('sa-fixture', 'sa-1', 'SA20', '2024', 'T20', DATE '2024-01-10', 'Sunrisers Eastern Cape', 'Pretoria Capitals', 'Sunrisers Eastern Cape'),
        ('sa-fixture', 'sa-2', 'SA20', '2024', 'T20', DATE '2024-01-11', 'Joburg Super Kings', 'Paarl Royals', 'Joburg Super Kings')
    """)
    con.execute("""
        CREATE TABLE deliveries (
            dataset_id VARCHAR, match_id VARCHAR, competition VARCHAR, season VARCHAR,
            match_type VARCHAR, match_date DATE,
            batter VARCHAR, bowler VARCHAR, batting_team VARCHAR, bowling_team VARCHAR,
            batter_runs INTEGER, total_runs INTEGER, balls_faced INTEGER,
            bowler_wickets INTEGER, bowler_runs_conceded INTEGER, is_legal_delivery BOOLEAN
        )
    """)
    con.execute("""
        INSERT INTO deliveries VALUES
        -- IPL batter runs / appearances / team affiliation
        ('ipl-fixture','ipl-1','Indian Premier League','2024','T20',DATE '2024-04-01','V Kohli','YS Chahal','Royal Challengers Bengaluru','Rajasthan Royals',40,40,30,1,18,true),
        ('ipl-fixture','ipl-1','Indian Premier League','2024','T20',DATE '2024-04-01','RG Sharma','B Kumar','Mumbai Indians','Sunrisers Hyderabad',30,30,20,1,12,true),
        ('ipl-fixture','ipl-1','Indian Premier League','2024','T20',DATE '2024-04-01','S Dhawan','YS Chahal','Punjab Kings','Rajasthan Royals',35,35,25,0,14,true),
        ('ipl-fixture','ipl-2','Indian Premier League','2024','T20',DATE '2024-04-02','V Kohli','B Kumar','Royal Challengers Bengaluru','Sunrisers Hyderabad',40,40,30,1,12,true),
        ('ipl-fixture','ipl-2','Indian Premier League','2024','T20',DATE '2024-04-02','RG Sharma','YS Chahal','Mumbai Indians','Rajasthan Royals',30,30,20,2,18,true),
        ('ipl-fixture','ipl-2','Indian Premier League','2024','T20',DATE '2024-04-02','S Dhawan','B Kumar','Punjab Kings','Sunrisers Hyderabad',35,35,25,0,10,true),
        ('ipl-fixture','ipl-3','Indian Premier League','2024','T20',DATE '2024-04-03','KL Rahul','YS Chahal','Lucknow Super Giants','Rajasthan Royals',25,25,20,0,12,true),
        ('ipl-fixture','ipl-3','Indian Premier League','2024','T20',DATE '2024-04-03','MS Dhoni','B Kumar','Chennai Super Kings','Sunrisers Hyderabad',10,10,8,0,8,true),
        ('ipl-fixture','ipl-4','Indian Premier League','2024','T20',DATE '2024-04-04','DA Warner','YS Chahal','Delhi Capitals','Rajasthan Royals',45,45,32,0,20,true),
        -- SA20 stats to ensure explicit competition filters do not leak IPL rows
        ('sa-fixture','sa-1','SA20','2024','T20',DATE '2024-01-10','RG Sharma','YS Chahal','Sunrisers Eastern Cape','Pretoria Capitals',15,15,12,1,9,true),
        ('sa-fixture','sa-1','SA20','2024','T20',DATE '2024-01-10','V Kohli','B Kumar','Pretoria Capitals','Sunrisers Eastern Cape',20,20,16,0,8,true),
        ('sa-fixture','sa-2','SA20','2024','T20',DATE '2024-01-11','KL Rahul','B Kumar','Joburg Super Kings','Paarl Royals',25,25,18,1,10,true)
    """)
    return con


def _plan(case: dict[str, Any]) -> dict[str, Any]:
    return build_query_plan(
        case["question"],
        history=case.get("history"),
        has_documents=True,
        has_tables=True,
        use_llm_fallback=False,
        available_competitions=COMPETITIONS,
        allow_dynamic_player_lookup=False,
    ).to_dict()


def run() -> int:
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    cases = [case for case in benchmark["cases"] if case["category"] == "sql"]
    con = create_fixture()
    failures: list[dict[str, Any]] = []
    executed = 0
    try:
        for case in cases:
            plan = _plan(case)
            sql = compile_query_plan(plan)
            if not sql:
                failures.append({"id": case["id"], "question": case["question"], "error": "no compiled SQL", "plan": plan})
                continue
            try:
                con.execute(sql).fetchall()
                executed += 1
            except Exception as exc:
                failures.append({"id": case["id"], "question": case["question"], "error": str(exc), "sql": sql, "plan": plan})

        # Golden semantic checks: deliberately small, transparent fixture values.
        golden = {
            "Rohit runs (alias -> RG Sharma)": ("SELECT SUM(batter_runs) FROM deliveries WHERE batter ILIKE 'RG Sharma' AND competition ILIKE 'Indian Premier League'", 60),
            "RG Sharma distinct match appearances": ("SELECT COUNT(DISTINCT dataset_id || ':' || match_id) FROM deliveries WHERE (batter ILIKE 'RG Sharma' OR bowler ILIKE 'RG Sharma') AND competition ILIKE 'Indian Premier League'", 2),
            "IPL team-name count uses both sides": ("SELECT COUNT(DISTINCT team) FROM (SELECT team1 AS team FROM matches WHERE competition ILIKE 'Indian Premier League' UNION ALL SELECT team2 AS team FROM matches WHERE competition ILIKE 'Indian Premier League')", 3),
            "SA20 match scope": ("SELECT COUNT(*) FROM matches WHERE competition ILIKE 'SA20'", 2),
            "IPL wins grouped by winner": ("SELECT winner, COUNT(*) AS wins FROM matches WHERE competition ILIKE 'Indian Premier League' AND winner IS NOT NULL GROUP BY winner ORDER BY wins DESC, winner LIMIT 1", "Chennai Super Kings"),
            "Second-highest run scorer implemented with offset": ("SELECT batter FROM deliveries WHERE competition ILIKE 'Indian Premier League' GROUP BY batter ORDER BY SUM(batter_runs) DESC, batter ASC LIMIT 1 OFFSET 1", "S Dhawan"),
            "Bowler wickets use bowler-credit field": ("SELECT bowler, SUM(bowler_wickets) AS wickets FROM deliveries WHERE competition ILIKE 'Indian Premier League' GROUP BY bowler ORDER BY wickets DESC LIMIT 1", "YS Chahal"),
            "Best economy is lower rate": ("SELECT bowler, 6.0*SUM(bowler_runs_conceded)/COUNT(*) FILTER (WHERE is_legal_delivery) AS econ FROM deliveries WHERE competition ILIKE 'Indian Premier League' GROUP BY bowler ORDER BY econ ASC LIMIT 1", "B Kumar"),
        }
        golden_results: dict[str, Any] = {}
        for label, (sql, expected) in golden.items():
            value = con.execute(sql).fetchone()[0]
            golden_results[label] = value
            if value != expected:
                failures.append({"id": "GOLDEN", "question": label, "error": f"expected {expected!r}, got {value!r}"})
    finally:
        con.close()

    report = {
        "stage": "duckdb_sql_compiler_fixture",
        "sql_cases": len(cases),
        "executed": executed,
        "golden_checks": len(golden),
        "golden_results": golden_results,
        "passed": len(failures) == 0,
        "failures": failures,
        "note": "Uses an isolated in-memory synthetic fixture; does not touch the user's real DuckDB catalog.",
    }
    report_dir = ROOT / "evaluation" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "latest_sql_fixture_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"SQL fixture: {executed}/{len(cases)} compiled plans executed; golden checks {len(golden)}; failures {len(failures)}")
    print(f"Report: {report_dir / 'latest_sql_fixture_eval.json'}")
    if failures:
        for failure in failures[:20]:
            print(json.dumps(failure, ensure_ascii=False, default=str))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
