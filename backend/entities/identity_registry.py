"""Offline Cricsheet People Register import and data-derived player resolution.

The registry is deliberately separate from match statistics.  It resolves a
human-readable player name to Cricsheet's stable person identifier; analytics
then filters imported delivery rows by that identifier.
"""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from backend.config import settings
from backend.entities.resolver import normalize_key

CRICSHEET_REGISTER_URL = "https://cricsheet.org/register/"
CRICSHEET_REGISTER_LICENSE = "Open Data Commons Attribution License"

_QUERY_STOP_WORDS = {
    "a", "an", "and", "any", "are", "batter", "bowler", "by", "did", "for", "has",
    "how", "in", "is", "many", "name", "named", "of", "player", "played", "runs",
    "more", "scored", "search", "the", "to", "what", "which", "who", "wickets",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot_id(people_path: Path, names_path: Path) -> str:
    digest = hashlib.sha256()
    for path in (people_path, names_path):
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def _ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """CREATE TABLE IF NOT EXISTS cricsheet_people_snapshots (
            snapshot_id VARCHAR PRIMARY KEY,
            source_url VARCHAR NOT NULL,
            source_license VARCHAR NOT NULL,
            retrieved_at VARCHAR NOT NULL,
            imported_at VARCHAR NOT NULL,
            people_sha256 VARCHAR NOT NULL,
            names_sha256 VARCHAR NOT NULL,
            people_path VARCHAR NOT NULL,
            names_path VARCHAR NOT NULL,
            people_count BIGINT NOT NULL,
            alias_count BIGINT NOT NULL,
            import_version VARCHAR NOT NULL
        )"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS cricsheet_people_aliases (
            snapshot_id VARCHAR NOT NULL,
            person_id VARCHAR NOT NULL,
            alias VARCHAR NOT NULL,
            alias_normalized VARCHAR NOT NULL,
            alias_kind VARCHAR NOT NULL
        )"""
    )


def _registry_root() -> Path:
    root = settings.data_dir / "cricket" / "identity_registry"
    root.mkdir(parents=True, exist_ok=True)
    return root


def import_people_registry(
    people_path: Path,
    names_path: Path,
    *,
    source_url: str = CRICSHEET_REGISTER_URL,
    source_license: str = CRICSHEET_REGISTER_LICENSE,
    retrieved_at: str | None = None,
) -> dict[str, Any]:
    """Import a versioned local snapshot of Cricsheet's People Register.

    The caller supplies already-downloaded CSV files.  This function never
    performs a network request, keeping answer-time and import-time behaviour
    explicit and offline once the snapshot is present.
    """
    people_path = Path(people_path)
    names_path = Path(names_path)
    if not people_path.is_file() or not names_path.is_file():
        raise FileNotFoundError("Both people.csv and names.csv must be supplied.")

    with people_path.open(encoding="utf-8-sig", newline="") as handle:
        people_rows = list(csv.DictReader(handle))
    with names_path.open(encoding="utf-8-sig", newline="") as handle:
        name_rows = list(csv.DictReader(handle))
    if not people_rows or not {"identifier", "name", "unique_name"}.issubset(people_rows[0]):
        raise ValueError("people.csv must contain identifier, name, and unique_name columns.")
    if name_rows and not {"identifier", "name"}.issubset(name_rows[0]):
        raise ValueError("names.csv must contain identifier and name columns.")

    snapshot_id = _snapshot_id(people_path, names_path)
    aliases: set[tuple[str, str, str, str]] = set()
    for row in people_rows:
        person_id = str(row.get("identifier") or "").strip()
        if not person_id:
            continue
        for field, kind in (("name", "source_name"), ("unique_name", "unique_name")):
            alias = str(row.get(field) or "").strip()
            normalized = normalize_key(alias)
            if normalized:
                aliases.add((person_id, alias, normalized, kind))
    for row in name_rows:
        person_id = str(row.get("identifier") or "").strip()
        alias = str(row.get("name") or "").strip()
        normalized = normalize_key(alias)
        if person_id and normalized:
            aliases.add((person_id, alias, normalized, "variant_name"))
    if not aliases:
        raise ValueError("The register contains no usable people aliases.")

    destination = _registry_root()
    stored_people = destination / f"{snapshot_id[:12]}_people.csv"
    stored_names = destination / f"{snapshot_id[:12]}_names.csv"
    if not stored_people.exists():
        shutil.copy2(people_path, stored_people)
    if not stored_names.exists():
        shutil.copy2(names_path, stored_names)

    con = duckdb.connect(str(settings.cricket_db), config={"enable_external_access": "false"})
    try:
        _ensure_tables(con)
        existing = con.execute(
            "SELECT snapshot_id FROM cricsheet_people_snapshots WHERE snapshot_id = ?", [snapshot_id]
        ).fetchone()
        if existing:
            return {"already_imported": True, "snapshot_id": snapshot_id}
        now = datetime.now(timezone.utc).isoformat()
        con.begin()
        con.execute(
            """INSERT INTO cricsheet_people_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                snapshot_id, source_url, source_license, retrieved_at or now, now,
                _sha256(people_path), _sha256(names_path), str(stored_people), str(stored_names),
                len(people_rows), len(aliases), "cricsheet_people_register_v1",
            ],
        )
        con.executemany(
            "INSERT INTO cricsheet_people_aliases VALUES (?, ?, ?, ?, ?)",
            [(snapshot_id, *item) for item in sorted(aliases)],
        )
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return {
        "already_imported": False,
        "snapshot_id": snapshot_id,
        "people_count": len(people_rows),
        "alias_count": len(aliases),
        "source_url": source_url,
        "source_license": source_license,
    }


def active_snapshot() -> dict[str, Any] | None:
    if not settings.cricket_db.exists():
        return None
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        tables = {str(row[0]).casefold() for row in con.execute("SHOW TABLES").fetchall()}
        if "cricsheet_people_snapshots" not in tables:
            return None
        row = con.execute(
            """SELECT snapshot_id, source_url, source_license, retrieved_at, imported_at,
                      people_sha256, names_sha256, people_count, alias_count, import_version
                 FROM cricsheet_people_snapshots ORDER BY imported_at DESC LIMIT 1"""
        ).fetchone()
        if not row:
            return None
        keys = (
            "snapshot_id", "source_url", "source_license", "retrieved_at", "imported_at",
            "people_sha256", "names_sha256", "people_count", "alias_count", "import_version",
        )
        return dict(zip(keys, row))
    finally:
        con.close()


def _phrases(question: str) -> list[str]:
    tokens = normalize_key(question).split()
    explicit_name_tokens = {
        match.group(1)
        for match in re.finditer(
            r"\b(?:player\s+(?:named\s+|called\s+)?|named\s+|called\s+)([a-z0-9]+)\b",
            normalize_key(question),
        )
    }
    phrases: list[str] = []
    for width in range(min(5, len(tokens)), 0, -1):
        for start in range(0, len(tokens) - width + 1):
            item = " ".join(tokens[start:start + width])
            if item and (
                any(token not in _QUERY_STOP_WORDS for token in item.split())
                or item in explicit_name_tokens
            ):
                phrases.append(item)
    return list(dict.fromkeys(phrases))


def _token_phrase_contains(container: str, candidate: str) -> bool:
    container_tokens = normalize_key(container).split()
    candidate_tokens = normalize_key(candidate).split()
    if not candidate_tokens or len(candidate_tokens) > len(container_tokens):
        return False
    width = len(candidate_tokens)
    return any(
        container_tokens[index:index + width] == candidate_tokens
        for index in range(len(container_tokens) - width + 1)
    )


def _explicit_player_name_cue(question: str, token: str) -> bool:
    """Allow a common-word surname only when the user explicitly names a player."""
    escaped = re.escape(token)
    return bool(re.search(
        rf"\b(?:player\s+(?:named\s+|called\s+)?|named\s+|called\s+){escaped}\b",
        question, flags=re.I,
    ))


def _labels_for_people(
    con: duckdb.DuckDBPyConnection, person_ids: list[str], dataset_scope: str,
) -> dict[str, set[str]]:
    if not person_ids:
        return {}
    tables = {str(row[0]).casefold() for row in con.execute("SHOW TABLES").fetchall()}
    if "deliveries_all" not in tables:
        return {}
    columns = {str(row[0]).casefold() for row in con.execute("DESCRIBE deliveries_all").fetchall()}
    placeholders = ", ".join("?" for _ in person_ids)
    scope_clause = " AND dataset_id = ?" if dataset_scope != "all" else ""
    params = [*person_ids, *([dataset_scope] if dataset_scope != "all" else [])]
    labels: dict[str, set[str]] = {}
    for id_column, label_column in (
        ("batter_person_id", "batter"),
        ("bowler_person_id", "bowler"),
        ("non_striker_person_id", "non_striker"),
        ("player_out_person_id", "player_out"),
    ):
        if id_column.casefold() not in columns:
            continue
        rows = con.execute(
            f"SELECT DISTINCT {id_column}, {label_column} FROM deliveries_all "
            f"WHERE {id_column} IN ({placeholders}) AND {label_column} IS NOT NULL{scope_clause}",
            params,
        ).fetchall()
        for person_id, label in rows:
            if person_id and label:
                labels.setdefault(str(person_id), set()).add(str(label))
    return labels


def _labels_matching_fragment(
    con: duckdb.DuckDBPyConnection, fragment: str, dataset_scope: str,
) -> dict[str, set[str]]:
    """Find scorecard labels with a SQL LIKE fragment and retain their IDs."""
    tables = {str(row[0]).casefold() for row in con.execute("SHOW TABLES").fetchall()}
    if "deliveries_all" not in tables or not fragment.strip():
        return {}
    columns = {str(row[0]).casefold() for row in con.execute("DESCRIBE deliveries_all").fetchall()}
    escaped_fragment = fragment.replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped_fragment}%"
    scope_clause = " AND dataset_id = ?" if dataset_scope != "all" else ""
    scope_params: list[Any] = [dataset_scope] if dataset_scope != "all" else []
    labels: dict[str, set[str]] = {}
    for id_column, label_column in (
        ("batter_person_id", "batter"),
        ("bowler_person_id", "bowler"),
        ("non_striker_person_id", "non_striker"),
        ("player_out_person_id", "player_out"),
    ):
        if label_column.casefold() not in columns:
            continue
        id_expr = id_column if id_column.casefold() in columns else "NULL::VARCHAR"
        rows = con.execute(
            f"SELECT DISTINCT {id_expr}, {label_column} FROM deliveries_all "
            f"WHERE {label_column} IS NOT NULL AND {label_column} ILIKE ?{scope_clause}",
            [pattern, *scope_params],
        ).fetchall()
        for person_id, label in rows:
            if not label:
                continue
            # SQL LIKE is useful for a first-name/surname fragment, but substring
            # hits must still land on a whole name token. Otherwise the common
            # word "more" can match the end of a surname such as "Cadmore".
            if not _token_phrase_contains(str(label), fragment):
                continue
            identity = str(person_id) if person_id else f"label:{normalize_key(str(label))}"
            labels.setdefault(identity, set()).add(str(label))
    return labels


def resolve_player_from_registry(question: str, dataset_scope: str = "all") -> dict[str, Any] | None:
    """Resolve a player phrase through the active local Register snapshot.

    The returned canonical label is observed in the selected imported scorecards.
    An ambiguous result intentionally contains candidates rather than guessing.
    """
    snapshot = active_snapshot()
    if not snapshot:
        return None
    con = duckdb.connect(str(settings.cricket_db), read_only=True)
    try:
        snapshot_id = str(snapshot["snapshot_id"])
        matches: list[tuple[str, str, str, str]] = []
        matched_text: str | None = None
        # Prefer an exact register alias. If a user supplies only a first or last
        # name (or a slightly longer fragment), use parameterized SQL LIKE
        # matching against the sourced alias register. The query phrase itself
        # is still matched against live delivery IDs below, so a register entry
        # with no representation in the selected snapshots cannot be selected.
        for phrase in _phrases(question):
            rows = con.execute(
                """SELECT person_id, alias, alias_kind, alias_normalized
                   FROM cricsheet_people_aliases
                   WHERE snapshot_id = ? AND alias_normalized = ?""",
                [snapshot_id, phrase],
            ).fetchall()
            if rows:
                matches = [(str(row[0]), str(row[1]), str(row[2]), str(row[3])) for row in rows]
                matched_text = str(rows[0][1])
                break
        if not matches:
            for phrase in _phrases(question):
                if len(phrase.replace(" ", "")) < 3:
                    continue
                rows = con.execute(
                    """SELECT person_id, alias, alias_kind, alias_normalized
                       FROM cricsheet_people_aliases
                       WHERE snapshot_id = ? AND alias_normalized LIKE ?
                          OR snapshot_id = ? AND ? LIKE '%' || alias_normalized || '%'
                       ORDER BY LENGTH(alias_normalized) DESC, alias_normalized
                       LIMIT 100""",
                    [snapshot_id, f"%{phrase}%", snapshot_id, phrase],
                ).fetchall()
                if rows:
                    rows = [
                        row for row in rows
                        if _token_phrase_contains(phrase, str(row[3]))
                        or _token_phrase_contains(str(row[3]), phrase)
                    ]
                    rows = [
                        row for row in rows
                        if not (
                            len(str(row[3]).split()) == 1
                            and str(row[3]).casefold() in _QUERY_STOP_WORDS
                            and not _explicit_player_name_cue(question, str(row[3]))
                        )
                    ]
                    if not rows:
                        continue
                    matches = [(str(row[0]), str(row[1]), str(row[2]), str(row[3])) for row in rows]
                    alias_mentions = [
                        (len(normalize_key(row[1])), row[1]) for row in matches
                        if _token_phrase_contains(phrase, row[3])
                    ]
                    matched_text = max(alias_mentions)[1] if alias_mentions else phrase
                    break
        if not matches:
            return None
        person_ids = sorted({row[0] for row in matches})
        labels = _labels_for_people(con, person_ids, dataset_scope)
        # One-word exact aliases are still broad search terms. Include other
        # locally observed labels containing that fragment so surname-only
        # requests become a clarification when multiple people are present.
        if matched_text and len(normalize_key(matched_text).split()) == 1:
            for identity, fragment_labels in _labels_matching_fragment(con, matched_text, dataset_scope).items():
                if identity.startswith("label:"):
                    continue
                labels.setdefault(identity, set()).update(fragment_labels)
                if identity not in person_ids:
                    person_ids.append(identity)
        candidates = []
        for person_id in person_ids:
            candidate_aliases = sorted({row[1] for row in matches if row[0] == person_id}, key=str.casefold)
            scorecard_labels = sorted(labels.get(person_id, set()), key=str.casefold)
            if scorecard_labels:
                candidates.append({
                    "person_id": person_id,
                    "canonical_name": scorecard_labels[0],
                    "scorecard_labels": scorecard_labels,
                    "matched_aliases": candidate_aliases,
                })
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "matched_text": matched_text,
                "candidates": candidates,
                "matched_by": "cricsheet_people_register",
                "provenance": snapshot,
            }
        candidate = candidates[0]
        return {
            "canonical_name": candidate["canonical_name"],
            "person_id": candidate["person_id"],
            "scorecard_labels": candidate["scorecard_labels"],
            "matched_text": matched_text,
            "matched_by": "cricsheet_people_register",
            "confidence": 1.0,
            "provenance": snapshot,
        }
    finally:
        con.close()
