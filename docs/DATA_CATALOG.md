# Offline Cricket Data Catalogue

The assistant answers from locally imported, versioned snapshots only.  It must
not silently supplement results with live web data.

## Structured match data

Use Cricsheet JSON archives because they include ball-by-ball deliveries and
event metadata such as fixture number and stage.  Record the source URL,
licence, retrieval date, source checksum, import timestamp, competition,
gender, format and date coverage in the dataset registry.

Recommended staged imports after at least 15–20 GB of free storage is available:

1. IPL and WPL.
2. Men's and women's international ODI, T20I and Test snapshots plus ICC events.
3. BBL, PSL, CPL and ILT20.

Cricsheet player identity is maintained separately from performance statistics.
See [Player identity and query execution](PLAYER_IDENTITY_AND_SQL.md) for the
versioned People Register import, archived-snapshot backfill, and join-free SQL
rules.

## Reference documents

Index the official MCC Laws and applicable ICC Test, ODI and T20 playing
conditions as distinct versioned documents.  Preserve their publication/version
date and format scope so retrieval never substitutes a rule from another format.

## Existing snapshot upgrade

After stopping the application, preview the metadata upgrade with:

```bash
.venv/bin/python scripts/backfill_cricsheet_event_metadata.py
```

Apply it only after review:

```bash
.venv/bin/python scripts/backfill_cricsheet_event_metadata.py --apply
```
