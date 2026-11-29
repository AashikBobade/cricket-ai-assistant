"""Lightweight alias-first cricket entity and terminology resolution."""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import PROJECT_ROOT

ALIASES_PATH = PROJECT_ROOT / "backend" / "resources" / "cricket_aliases.json"


def normalize_key(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def load_aliases() -> dict[str, Any]:
    try:
        value = json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _alias_entries(kind: str) -> list[tuple[str, str]]:
    section = load_aliases().get(kind, {})
    entries: list[tuple[str, str]] = []
    if not isinstance(section, dict):
        return entries
    for canonical, aliases in section.items():
        for alias in [canonical, *(aliases if isinstance(aliases, list) else [])]:
            key = normalize_key(str(alias))
            if key:
                entries.append((key, str(canonical)))
    return sorted(entries, key=lambda pair: len(pair[0]), reverse=True)


def resolve_alias(text: str, kind: str) -> str | None:
    """Resolve the longest unambiguous alias phrase contained in ``text``.

    Short aliases can collide (for example, initials shared by different teams).
    Ambiguous aliases are not guessed; the caller may resolve them against the live
    imported catalogue or ask the user to disambiguate.
    """
    normalized = normalize_key(text)
    padded = f" {normalized} "
    matches = [
        (len(alias), alias, canonical)
        for alias, canonical in _alias_entries(kind)
        if alias and f" {alias} " in padded
    ]
    if not matches:
        return None
    longest = max(length for length, _, _ in matches)
    candidates = sorted({canonical for length, _, canonical in matches if length == longest})
    if len(candidates) == 1:
        return candidates[0]
    # Alias preferences resolve known scorecard-name collisions. This is entity
    # resolution metadata only; it never contains player statistics or affiliations.
    if kind == "players":
        preferences = load_aliases().get("player_alias_preferences", {})
        preference = next(
            (target for alias, target in preferences.items() if normalize_key(alias) in {item[1] for item in matches if item[2] in candidates}),
            None,
        )
        if preference and preference in candidates:
            return str(preference)

        # If the local catalogue contains only one of the competing scorecard
        # labels, prefer that observed source label. Do not invent a player.
        try:
            from backend.entities.catalog import read_player_catalog
            activity = {
                str(item.get("player")): (str(item.get("last_seen") or ""), int(item.get("distinct_matches") or 0))
                for item in read_player_catalog()
            }
            observed = [candidate for candidate in candidates if candidate in activity]
            if len(observed) == 1:
                return observed[0]
            if len(observed) > 1:
                observed.sort(key=lambda candidate: activity[candidate], reverse=True)
                if activity[observed[0]] != activity[observed[1]]:
                    return observed[0]
        except Exception:
            pass

    # Prefer a full canonical source label only when it is itself explicitly present.
    canonical_mentions = [
        canonical for canonical in candidates
        if f" {normalize_key(canonical)} " in padded
    ]
    return canonical_mentions[0] if len(canonical_mentions) == 1 else None


def extract_alias(text: str, kind: str) -> str | None:
    """Return the canonical entity for the longest alias mentioned in a question."""
    return resolve_alias(text, kind)


def resolve_competition(text: str, available: list[str] | None = None) -> str | None:
    """Resolve a named competition against the imported registry and alias map."""
    normalized = normalize_key(text)
    known = available or []
    registry_aliases: list[tuple[str, str]] = []
    for canonical, aliases in load_aliases().get("competitions", {}).items():
        for alias in [canonical, *(aliases if isinstance(aliases, list) else [])]:
            registry_aliases.append((normalize_key(str(alias)), str(canonical)))
    for actual in sorted(known, key=lambda value: len(normalize_key(value)), reverse=True):
        actual_key = normalize_key(actual)
        if actual_key and f" {actual_key} " in f" {normalized} ":
            return actual
    for alias, canonical in sorted(registry_aliases, key=lambda item: len(item[0]), reverse=True):
        if alias and f" {alias} " in f" {normalized} ":
            matches = [value for value in known if normalize_key(value) == normalize_key(canonical)]
            if matches:
                return matches[0]
            # If the registry has a competition with an alias substring, use that actual value.
            matches = [value for value in known if normalize_key(canonical) in normalize_key(value)]
            if matches:
                return matches[0]
            return canonical
    return None


def dynamic_player_names() -> list[str]:
    """Read the generated top-200 player inventory, refreshing it lazily if absent."""
    from backend.entities.catalog import read_player_catalog, refresh_player_catalog

    catalog = read_player_catalog()
    if not catalog:
        try:
            catalog = refresh_player_catalog().get("players", [])
        except Exception:
            catalog = []
    return [str(item.get("player")) for item in catalog if item.get("player")]


def resolve_player(text: str, *, allow_fuzzy: bool = True) -> dict[str, Any] | None:
    """Resolve a player alias to the Cricsheet label; never infer a statistic or team."""
    alias = extract_alias(text, "players")
    if alias:
        return {"canonical_name": alias, "matched_by": "alias", "confidence": 1.0}

    names = dynamic_player_names()
    normalized = normalize_key(text)
    padded = f" {normalized} "
    exact_mentions = [name for name in names if f" {normalize_key(name)} " in padded]
    if exact_mentions:
        exact_mentions.sort(key=lambda value: len(normalize_key(value)), reverse=True)
        return {"canonical_name": exact_mentions[0], "matched_by": "catalogue", "confidence": 1.0}

    # Fuzzy matching is intentionally conservative. Ambiguous short tokens are not mapped.
    if allow_fuzzy and len(normalized) >= 7:
        scored = sorted(
            ((SequenceMatcher(None, normalized, normalize_key(name)).ratio(), name) for name in names),
            reverse=True,
        )
        if scored and scored[0][0] >= 0.90:
            if len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.06:
                return {
                    "canonical_name": scored[0][1],
                    "matched_by": "fuzzy_catalogue",
                    "confidence": round(scored[0][0], 3),
                }
    return None


def extract_player_from_question(question: str) -> dict[str, Any] | None:
    alias = extract_alias(question, "players")
    if alias:
        return {"canonical_name": alias, "matched_by": "alias", "confidence": 1.0}
    names = dynamic_player_names()
    normalized_question = f" {normalize_key(question)} "
    matches = [name for name in names if f" {normalize_key(name)} " in normalized_question]
    if matches:
        matches.sort(key=lambda value: len(normalize_key(value)), reverse=True)
        return {"canonical_name": matches[0], "matched_by": "catalogue", "confidence": 1.0}
    return None


def expand_terminology(question: str) -> list[str]:
    """Return alias/terminology expansions, preserving the original query first."""
    expansions: list[str] = [question]
    normalized = normalize_key(question)
    terms = load_aliases().get("terms", {})
    for alias, mapped in sorted(terms.items(), key=lambda item: len(normalize_key(item[0])), reverse=True):
        key = normalize_key(alias)
        if key and f" {key} " in f" {normalized} ":
            additions = mapped if isinstance(mapped, list) else [str(mapped)]
            expansions.append(" ".join([question, *[str(item) for item in additions]]))
    return list(dict.fromkeys(expansions))
