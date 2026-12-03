# Competition and team registry

Cricket AI discovers competitions and teams from the imported DuckDB dataset registry. Application routing, competition filters, competition labels, and team catalog lookup must not require league-specific Python branches.

## How discovery works

- `db.list_datasets()` provides the competitions recorded for each imported dataset.
- `resolve_competitions()` resolves explicit competition names and unambiguous initials against that live inventory. `resolve_competition_candidates()` also uses data-derived name fragments and returns every plausible match for clarification. A newly imported competition becomes available without a code change.
- `dataset_store.team_catalog()` reads team labels from `matches_all` and can scope the result to a competition and selected dataset.
- `resolve_team()` first checks optional competition-specific alias metadata, then matches exact normalized source labels from the live catalogue. It does not guess unknown short names.
- Team-history aliases live under `team_aliases_by_competition` in `backend/resources/cricket_aliases.json`. An absent mapping means source labels are retained unchanged. Do not add generic global aliases for team names that may collide between competitions.

## Adding a competition

Import its match data. Its competition name and source team labels will be available automatically. No application code should need to mention that competition by name. Add curated alias entries only when the imported source contains known historical spellings that genuinely need consolidation. Keep those entries under the exact competition key.

## Player identity and nicknames

Player scorecard labels and statistics come from the imported cricket data. Full names and nicknames are a separate identity metadata layer. Entries in `player_identity` are explicitly marked with their provenance (currently `curated_project_alias_registry`). Answers must disclose this source and must not claim a nickname came from DuckDB unless a future imported identity source actually supplies it. Performance figures remain SQL-derived.
