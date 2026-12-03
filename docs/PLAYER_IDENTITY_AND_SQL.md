# Player identity and query execution

Cricket AI keeps player identity separate from player statistics. Statistics are
always calculated from the locally imported Cricsheet snapshots.

## Cricsheet People Register

The local identity layer uses Cricsheet's [`people.csv` and `names.csv`](https://cricsheet.org/register/).
The register supplies stable person identifiers, source names, unique names, and
alternate names. Cricsheet publishes the register under the Open Data Commons
Attribution License. A copy of the source CSVs is stored under
`data/cricket/identity_registry/`; the DuckDB snapshot record includes source URL,
license, retrieval/import times, SHA-256 checksums, and the import version.

Download the two CSV files from Cricsheet's Register page, then import the local
copies:

```bash
.venv/bin/python scripts/import_cricsheet_people_register.py /path/to/people.csv /path/to/names.csv
```

The import command is local-only; it does not fetch the network. Re-importing the
same CSV contents is idempotent, while changed source contents create a new
versioned snapshot.

## Backfill existing snapshots

New JSON imports store Cricsheet person identifiers on batter, bowler,
non-striker, and dismissed-player delivery rows. Existing archived imports can be
upgraded from their retained source ZIPs. Stop the app first, preview the fields
and row counts, then apply:

```bash
.venv/bin/python scripts/backfill_cricsheet_player_ids.py
.venv/bin/python scripts/backfill_cricsheet_player_ids.py --apply
```

This backfill adds nullable columns and fills them from the original archived
Cricsheet ZIPs. It does not delete or replace match or delivery rows.

## Name resolution

Resolution searches exact sourced aliases first. If an exact name is absent, a
parameterized SQL `LIKE` search checks name fragments against the People Register
and every scorecard label in the selected imported scope. The resulting source
labels are mapped to stable person IDs when the snapshot backfill is available.
If a fragment matches more than one imported person, the assistant asks which
person is intended. The small recent-player catalogue is no longer the limit on
which players can be found.

Competition fragments are checked against the live imported competition
inventory. A partial name that matches multiple competitions is clarified rather
than silently assigned.

## SQL rules

Planner SQL may read one physical table per query and may not use SQL joins or
cross-table subqueries. If a question needs match-level and delivery-level
evidence, the planner can issue up to four independent SELECT queries. Each must
return `dataset_id` and `match_id`; the orchestration layer combines result groups
only on that pair of keys. Query validation, read-only DuckDB execution, timeouts,
row limits, and one repair attempt still apply to every query separately.

The normal match analytics views are backed by denormalized competition, season,
format, and match-stage fields on delivery rows, so common filters do not need a
join.
