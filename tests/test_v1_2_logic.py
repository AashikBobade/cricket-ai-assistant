import ast
import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_files_parse():
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_importer_is_append_only():
    source = (ROOT / "backend/services/dataset_store.py").read_text(encoding="utf-8")
    assert "INSERT INTO matches_all BY NAME" in source
    assert "INSERT INTO deliveries_all BY NAME" in source
    assert "CREATE OR REPLACE TABLE matches" not in source
    assert "CREATE OR REPLACE TABLE deliveries" not in source


def test_document_page_provenance_is_retained():
    source = (ROOT / "backend/services/documents.py").read_text(encoding="utf-8")
    assert "getattr(item, \"prov\", None)" in source
    assert "page_no" in source
    assert "iterate_items(traverse_pictures=True)" in source
    assert "DOCLING_EXTRACTION_COMPLETE" in source


def test_persistent_conversations_round_trip(tmp_path, monkeypatch):
    from backend.config import settings
    from backend import db

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()
    conversation = db.create_conversation("Persistence test")
    conversation_id = conversation["conversation_id"]
    db.append_message(conversation_id, "user", "Who scored the most runs?", mode="quick")
    db.append_message(
        conversation_id,
        "assistant",
        "V Kohli scored 9,336 runs.",
        mode="quick",
        route="sql",
        sql="SELECT batter, SUM(batter_runs) FROM deliveries GROUP BY batter",
        rows=[{"batter": "V Kohli", "runs": 9336}],
    )

    restored = db.get_conversation(conversation_id)
    assert restored is not None
    assert len(restored["messages"]) == 2
    assert restored["messages"][1]["rows"] == [{"batter": "V Kohli", "runs": 9336}]
    assert restored["messages"][1]["sql"].startswith("SELECT")


def test_cricsheet_parser_preserves_multiple_dismissals(tmp_path):
    from backend.domains.cricket.ingest_cricsheet import parse_zip_to_frames

    match = {
        "meta": {"data_version": "1.0.0"},
        "info": {
            "teams": ["Team A", "Team B"],
            "dates": ["2025-01-01"],
            "event": {"name": "Test League", "match_number": 45, "stage": "Final"},
            "registry": {"people": {
                "Batter A": "person-a", "Bowler B": "person-b", "Batter C": "person-c",
            }},
            "season": "2025",
            "match_type": "T20",
            "gender": "male",
            "outcome": {"winner": "Team A"},
        },
        "innings": [{
            "team": "Team A",
            "overs": [{
                "over": 0,
                "deliveries": [{
                    "batter": "Batter A",
                    "bowler": "Bowler B",
                    "non_striker": "Batter C",
                    "runs": {"batter": 1, "extras": 0, "total": 1},
                    "wickets": [
                        {"kind": "run out", "player_out": "Batter C"},
                        {"kind": "caught", "player_out": "Batter A"},
                    ],
                }],
            }],
        }],
    }
    archive_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("match-001.json", json.dumps(match))

    matches, deliveries = parse_zip_to_frames(archive_path)
    assert len(matches) == 1
    assert len(deliveries) == 1
    row = deliveries.iloc[0]
    assert row["wicket_count"] == 2
    assert row["bowler_wickets"] == 1
    assert row["batter_person_id"] == "person-a"
    assert row["bowler_person_id"] == "person-b"
    assert row["player_out_person_id"] == "person-c"
    assert row["match_type"] == "T20"
    assert row["gender"] == "male"
    assert json.loads(row["wickets_json"])[0]["kind"] == "run out"
    match_row = matches.iloc[0]
    assert match_row["event_match_number"] == "45"
    assert match_row["event_stage"] == "Final"
    assert json.loads(match_row["event_json"])["name"] == "Test League"


def test_route_and_metric_templates(monkeypatch, tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend import db
    from backend.config import settings

    # Every test uses an isolated metadata database; never read or mutate the
    # developer's real data/metadata.sqlite3 while running pytest.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()

    from backend.agents.graph import choose_route, resolve_followup_question
    from backend.services.nl2sql import deterministic_sql

    assert choose_route("What can you do?", True, True) == "general"
    assert choose_route(
        "What happens when a batter is dismissed through a run-out?", True, True
    ) == "rag"
    assert choose_route("Which bowler took the most wickets?", True, True) == "sql"
    assert choose_route("Which team won the most matches?", True, True) == "sql"
    assert choose_route("Who scored the most runs?", True, True) == "sql"
    assert choose_route("How many run outs are in the dataset?", True, True) == "sql"

    team_sql = deterministic_sql("Which team won the most matches?", "all")
    assert "GROUP BY winner" in team_sql
    assert "competition" not in team_sql.lower()

    batting_sql = deterministic_sql("Compare the top five run scorers", "all")
    assert "SUM(batter_runs)" in batting_sql
    assert "SUM(balls_faced)" in batting_sql
    assert "is_wicket" not in batting_sql
    assert "total_runs" not in batting_sql

    bowling_sql = deterministic_sql("Which bowler took the most wickets?", "all")
    assert "SUM(bowler_wickets)" in bowling_sql

    history = [{"role": "user", "content": "How many matches are in the dataset?"}]
    result = resolve_followup_question("what about previous dataset", history)
    assert "How many matches are in the dataset?" in result
    assert "previous imported dataset" in result



def test_deterministic_sql_does_not_open_dataset_registry_for_generic_questions(monkeypatch):
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")
    from backend import db
    from backend.services.nl2sql import deterministic_sql

    def unexpected_registry_access():
        raise AssertionError("Generic deterministic SQL must not query the dataset registry")

    monkeypatch.setattr(db, "list_datasets", unexpected_registry_access)
    sql = deterministic_sql("Which team won the most matches?", "all")
    assert sql is not None
    assert "GROUP BY winner" in sql


def test_competition_alias_uses_registered_value(monkeypatch):
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")
    from backend import db
    from backend.services.nl2sql import deterministic_sql

    monkeypatch.setattr(
        db,
        "list_datasets",
        lambda: [{
            "dataset_id": "dataset-ipl",
            "competitions": ["Indian Premier League"],
        }],
    )
    sql = deterministic_sql("Who scored the most runs in IPL?", "dataset-ipl")
    assert sql is not None
    assert "Indian Premier League" in sql


def test_documents_can_be_scoped_to_a_dataset(tmp_path, monkeypatch):
    from backend.config import settings
    from backend import db

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()
    db.add_document(
        "doc-global", "cricket", "global-rules.txt", str(tmp_path / "global.txt"),
        "document", "ready", "hash-global", "all",
    )
    db.add_document(
        "doc-sa20", "cricket", "sa20-rules.txt", str(tmp_path / "sa20.txt"),
        "document", "ready", "hash-sa20", "dataset-sa20",
    )
    db.add_chunks([
        {
            "chunk_id": "chunk-global", "workspace_id": "cricket",
            "document_id": "doc-global", "filename": "global-rules.txt",
            "page_number": 1, "section": "No ball", "content": "No ball rules and penalty.",
            "dataset_scope": "all",
        },
        {
            "chunk_id": "chunk-sa20", "workspace_id": "cricket",
            "document_id": "doc-sa20", "filename": "sa20-rules.txt",
            "page_number": 2, "section": "SA20 conditions", "content": "SA20 playing conditions.",
            "dataset_scope": "dataset-sa20",
        },
    ])

    global_docs = {item["document_id"] for item in db.list_documents("cricket")}
    assert global_docs == {"doc-global", "doc-sa20"}
    assert db.get_document("doc-sa20")["dataset_scope"] == "dataset-sa20"
    assert len(db.keyword_search("cricket", "no ball", dataset_scope="dataset-sa20")) == 1
    assert db.keyword_search("cricket", "SA20 conditions", dataset_scope="all")


def test_dataset_scope_defaults_to_all_and_honours_explicit_history(monkeypatch):
    import sys
    import types
    # Scope resolution itself does not execute DuckDB; stub the optional engine so
    # this small unit test can run in minimal CI environments.
    monkeypatch.setitem(sys.modules, "duckdb", types.SimpleNamespace())
    from backend import db
    from backend.services.dataset_store import resolve_dataset_scope

    monkeypatch.setattr(db, "list_datasets", lambda: [
        {"dataset_id": "newer", "dataset_name": "SA20"},
        {"dataset_id": "older", "dataset_name": "IPL"},
    ])
    assert resolve_dataset_scope(None) == "all"
    assert resolve_dataset_scope("all") == "all"
    assert resolve_dataset_scope("older") == "older"
    assert resolve_dataset_scope("all", "How many matches in the previous dataset?") == "older"
    assert resolve_dataset_scope("all", "How many matches in the latest dataset?") == "newer"


def test_document_deletion_removes_chunks_fts_and_saved_source_payload(tmp_path, monkeypatch):
    from backend.config import settings
    from backend import db

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()
    file_path = tmp_path / "rulebook.pdf"
    file_path.write_bytes(b"sample")
    db.add_document(
        "doc-delete", "cricket", "rulebook.pdf", str(file_path),
        "document", "ready", "sha-doc", "all",
    )
    db.add_chunks([{
        "chunk_id": "chunk-delete", "workspace_id": "cricket",
        "document_id": "doc-delete", "filename": "rulebook.pdf",
        "page_number": 39, "section": "No ball", "content": "A no ball penalty is one run.",
        "dataset_scope": "all",
    }])
    conversation = db.create_conversation("Delete test")
    db.append_message(
        conversation["conversation_id"], "assistant", "A no ball is one run.",
        sources=[{"document_id": "doc-delete", "filename": "rulebook.pdf", "content": "A no ball penalty is one run."}],
    )

    deleted = db.delete_document_metadata("doc-delete")
    assert deleted is not None
    assert db.get_document("doc-delete") is None
    assert db.keyword_search("cricket", "no ball") == []
    restored = db.get_conversation(conversation["conversation_id"])
    assert restored["messages"][0]["sources"] == []


def test_table_catalog_tracks_document_ownership(tmp_path, monkeypatch):
    from backend.config import settings
    from backend import db

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()
    db.register_table(
        "cricket", "upload_abcd1234_data", "scores.csv", 2,
        {"columns": [{"name": "runs", "type": "INTEGER"}]},
        document_id="abcd1234-0000-0000-0000-000000000000",
    )
    records = db.list_tables_for_document("abcd1234-0000-0000-0000-000000000000")
    assert len(records) == 1
    assert records[0]["table_name"] == "upload_abcd1234_data"


def test_qdrant_filter_uses_sqlite_approved_document_ids():
    qdrant_models = pytest.importorskip("qdrant_client.models")
    from backend.services.vector_store import build_search_filter

    empty_filter = build_search_filter("cricket", [])
    assert empty_filter is None
    scoped_filter = build_search_filter("cricket", ["doc-odi", "doc-global"])
    assert scoped_filter is not None
    document_condition = next(
        item for item in scoped_filter.must
        if isinstance(item, qdrant_models.FieldCondition) and item.key == "document_id"
    )
    assert isinstance(document_condition.match, qdrant_models.MatchAny)
    assert set(document_condition.match.any) == {"doc-odi", "doc-global"}


def test_chat_api_model_defaults_to_all_datasets():
    from backend.models import ChatRequest

    request = ChatRequest(conversation_id="chat-1", question="How many matches are there?")
    assert request.dataset_scope == "all"


def test_delete_dataset_record_tombstones_legacy_snapshot(tmp_path, monkeypatch):
    from backend.config import settings
    from backend import db

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()
    db.add_dataset({
        "dataset_id": "legacy-1",
        "dataset_name": "Legacy IPL",
        "source_filename": "catalog_v1_backup.duckdb",
        "source_sha256": "sha-legacy",
        "match_fingerprint": "fingerprint-legacy",
        "source_type": "legacy_catalog_snapshot",
        "matches_count": 10,
        "deliveries_count": 100,
    })
    db.delete_dataset_record("legacy-1")
    assert db.get_dataset("legacy-1") is None
    assert db.is_legacy_dataset_tombstoned("sha-legacy", "fingerprint-legacy")
