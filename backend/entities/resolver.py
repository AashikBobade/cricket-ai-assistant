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


def extract_alias(
    text: str,
    kind: str,
    *,
    competition: str | None = None,
) -> str | None:
    """Resolve player aliases or a team alias in an explicit competition scope.

    Team aliases are never resolved from a global league-agnostic list. If the
    caller omits a competition, only the live source-team catalogue can resolve
    the entity through :func:`resolve_team`.
    """
    if kind != "teams":
        return resolve_alias(text, kind)

    selected_competition = competition or resolve_competition(text)
    if not selected_competition:
        return None
    sections = load_aliases().get("team_aliases_by_competition", {})
    if not isinstance(sections, dict):
        return None
    selected = next(
        (value for key, value in sections.items()
         if normalize_key(str(key)) == normalize_key(selected_competition)),
        None,
    )
    if not isinstance(selected, dict):
        return None
    normalized = normalize_key(text)
    padded = f" {normalized} "
    matches: list[tuple[int, str, str]] = []
    for canonical, aliases in selected.items():
        for alias in [canonical, *(aliases if isinstance(aliases, list) else [])]:
            key = normalize_key(str(alias))
            if key and f" {key} " in padded:
                matches.append((len(key), key, str(canonical)))
    if not matches:
        return None
    longest = max(item[0] for item in matches)
    candidates = {canonical for length, _, canonical in matches if length == longest}
    return next(iter(candidates)) if len(candidates) == 1 else None


def resolve_team(
    text: str,
    *,
    competition: str | None = None,
    dataset_scope: str = "all",
) -> dict[str, Any] | None:
    """Resolve a team using competition-scoped aliases and live source labels.

    The imported catalogue supplies canonical source labels for every competition.
    Curated aliases are consulted only for the explicitly scoped competition. This
    means newly imported leagues work without adding names or rosters to code.
    """
    # Explicit curated aliases are useful for historical spellings, but only inside
    # the supplied competition namespace.
    if competition:
        mapped = extract_alias(text, "teams", competition=competition)
        if mapped:
            return {
                "canonical_name": mapped,
                "matched_by": "competition_alias_registry",
                "confidence": 1.0,
            }

    try:
        from backend.services.dataset_store import team_catalog
        source_names = team_catalog(competition=competition, dataset_scope=dataset_scope)
    except Exception:
        source_names = []

    normalized_text = f" {normalize_key(text)} "
    matches: list[tuple[int, str]] = []
    for source_name in source_names:
        key = normalize_key(source_name)
        if key and f" {key} " in normalized_text:
            matches.append((len(key), source_name))
    # A short team reference is common in a follow-up (for example, "Chennai?").
    # Accept it only when it is an unambiguous contiguous part of one imported
    # source label in the already-selected competition.  This remains catalogue
    # grounded and deliberately declines ambiguous labels such as "Mumbai" when
    # more than one imported team contains that term.
    if not matches:
        query_key = normalize_key(text)
        if 1 <= len(query_key.split()) <= 3:
            for source_name in source_names:
                source_key = normalize_key(source_name)
                if query_key and f" {query_key} " in f" {source_key} ":
                    matches.append((len(source_key), source_name))
    if not matches:
        return None
    longest = max(length for length, _ in matches)
    candidates = sorted({name for length, name in matches if length == longest})
    if len(candidates) != 1:
        return None
    return {
        "canonical_name": candidates[0],
        "matched_by": "imported_team_catalogue",
        "confidence": 1.0,
    }


def _competition_initials(value: str) -> str:
    """Build an acronym from a live competition display name.

    This lets newly imported competitions be addressable by their initials without
    adding league-specific conditionals to the application code.
    """
    ignored = {"the", "of", "and", "a", "an"}
    words = [word for word in normalize_key(value).split() if word and word not in ignored]
    return "".join(word[0] for word in words).casefold()


def competition_alias_index(available: list[str] | None = None) -> dict[str, set[str]]:
    """Create aliases from the current imported competition inventory.

    Canonical names come from the dataset registry, not a hard-coded list of
    tournaments. Initials are derived from each canonical display name. An optional
    user-maintained alias section may supplement the generated entries.
    """
    if available is None:
        try:
            from backend import db
            available = sorted({
                str(value).strip()
                for item in db.list_datasets()
                for value in item.get("competitions", [])
                if str(value).strip()
            })
        except Exception:
            available = []

    aliases: dict[str, set[str]] = {}
    for canonical in available:
        canonical = str(canonical).strip()
        if not canonical:
            continue
        candidates = {normalize_key(canonical)}
        initials = _competition_initials(canonical)
        if len(initials) >= 2:
            candidates.add(initials)
        for alias in candidates:
            if alias:
                aliases.setdefault(alias, set()).add(canonical)

    # Optional custom aliases are data, not code-level tournament cases. They are
    # only attached when their target is present in the selected imported scope.
    custom = load_aliases().get("competition_aliases", {})
    if isinstance(custom, dict):
        available_by_key = {normalize_key(value): value for value in available}
        for canonical, values in custom.items():
            actual = available_by_key.get(normalize_key(str(canonical)))
            if not actual:
                continue
            for alias in values if isinstance(values, list) else [values]:
                key = normalize_key(str(alias))
                if key:
                    aliases.setdefault(key, set()).add(actual)
    return aliases


def resolve_competitions(text: str, available: list[str] | None = None) -> list[str]:
    """Return every unambiguous competition explicitly mentioned in ``text``.

    The inventory is discovered from imported dataset metadata. This supports
    comparisons/corrections involving newly imported competitions without adding
    competition names to application code.
    """
    normalized = normalize_key(text)
    if not normalized:
        return []
    aliases = competition_alias_index(available)
    padded = f" {normalized} "
    found: list[tuple[int, int, str]] = []
    for alias, targets in aliases.items():
        if not alias:
            continue
        if alias.isalnum() and len(alias) <= 4:
            match = re.search(rf"\b{re.escape(alias)}\b", normalized)
        else:
            match = re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized)
        if not match or len(targets) != 1:
            continue
        found.append((match.start(), -len(alias), next(iter(targets))))

    result: list[str] = []
    seen: set[str] = set()
    for _, _, canonical in sorted(found):
        key = normalize_key(canonical)
        if key not in seen:
            seen.add(key)
            result.append(canonical)
    return result


def resolve_competition(text: str, available: list[str] | None = None) -> str | None:
    """Resolve one competition from the live imported inventory.

    Exact display names take precedence. Derived initials are accepted only when
    they identify exactly one imported competition; ambiguous initials are not
    guessed. If multiple competitions are mentioned, return the first by text
    position and let callers that need comparisons use :func:`resolve_competitions`.
    """
    matches = resolve_competitions(text, available)
    return matches[0] if matches else None


def player_identity_record(canonical_scorecard_name: str) -> dict[str, Any] | None:
    """Return curated identity metadata for a scorecard label, if available.

    Identity metadata is deliberately separate from DuckDB match statistics.
    Callers must preserve this provenance distinction in user-facing answers.
    """
    records = load_aliases().get("player_identity", {})
    if not isinstance(records, dict):
        return None
    record = records.get(canonical_scorecard_name)
    return record if isinstance(record, dict) else None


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
    try:
        from backend.entities.identity_registry import resolve_player_from_registry
        registry_match = resolve_player_from_registry(text)
        if registry_match and not registry_match.get("ambiguous"):
            return registry_match
    except Exception:
        pass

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
    # The imported Cricsheet People Register is the primary identity source. It
    # is searched before the small recent-player cache so historical players are
    # discoverable without adding player-specific rules to this module.
    try:
        from backend.entities.identity_registry import resolve_player_from_registry
        registry_match = resolve_player_from_registry(question)
        if registry_match:
            return registry_match
    except Exception:
        # Identity lookup must never make ordinary SQL planning unavailable when
        # a user has not imported a local People Register snapshot yet.
        pass

    alias = extract_alias(question, "players")
    if alias:
        section = load_aliases().get("players", {})
        candidates = [alias, *(section.get(alias, []) if isinstance(section, dict) else [])]
        normalized_question = f" {normalize_key(question)} "
        matched = [
            value for value in candidates
            if f" {normalize_key(str(value))} " in normalized_question
        ]
        matched.sort(key=lambda value: len(normalize_key(str(value))), reverse=True)
        return {
            "canonical_name": alias,
            "matched_by": "alias",
            "matched_text": str(matched[0]) if matched else alias,
            "confidence": 1.0,
        }
    names = dynamic_player_names()
    normalized_question = f" {normalize_key(question)} "
    matches = [name for name in names if f" {normalize_key(name)} " in normalized_question]
    if matches:
        matches.sort(key=lambda value: len(normalize_key(value)), reverse=True)
        return {
            "canonical_name": matches[0], "matched_by": "catalogue",
            "matched_text": matches[0], "confidence": 1.0,
        }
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
