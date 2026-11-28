"""Regression tests for Cricket AI V1.2.4 format-aware retrieval and SQL semantics."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_files_parse():
    for path in ROOT.rglob("*.py"):
        if ".venv" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_format_detection_and_routing():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.agents.graph import choose_route
    from backend.services.retrieval import detect_requested_formats

    assert detect_requested_formats("What are no-ball rules in ODI?") == ["ODI"]
    assert set(detect_requested_formats("Any rule different in T20 than ODI cricket?")) == {"ODI", "T20"}
    assert choose_route("What are the rules regarding a no-ball in ODI?", True, True) == "rag"
    assert choose_route("Any rule that is different in T20 than ODI cricket?", True, True) == "rag"
    assert choose_route("How many overs are there in T20 and ODI?", True, True) == "general"


def test_standard_overs_answer_bypasses_sql():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.agents.graph import _general_answer
    from backend.services.nl2sql import deterministic_sql

    question = "How many overs are there in T20 and how many in ODI?"
    assert deterministic_sql(question, "all") is None
    answer = _general_answer(question)
    assert "T20/T20I: 20 overs per side" in answer
    assert "ODI: 50 overs per side" in answer
    assert "interruptions" in answer


def test_format_scope_eligibility_and_fts(tmp_path, monkeypatch):
    from backend import db
    from backend.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()

    records = [
        ("doc-global", "global-laws.pdf", "ALL_FORMATS", "all", "General cricket laws"),
        ("doc-odi", "odi-conditions.pdf", "ODI", "all", "ODI no-ball conditions"),
        ("doc-t20", "t20-conditions.pdf", "T20", "all", "T20 no-ball conditions"),
    ]
    chunk_rows = []
    for document_id, filename, format_scope, dataset_scope, content in records:
        db.add_document(
            document_id, "cricket", filename, str(tmp_path / filename),
            "document", "ready", f"hash-{document_id}", dataset_scope, format_scope,
        )
        chunk_rows.append({
            "chunk_id": f"chunk-{document_id}",
            "workspace_id": "cricket",
            "document_id": document_id,
            "filename": filename,
            "page_number": 1,
            "section": "No ball",
            "content": content,
            "dataset_scope": dataset_scope,
            "format_scope": format_scope,
        })
    db.add_chunks(chunk_rows)

    odi_ids = {item["document_id"] for item in db.list_retrieval_documents(format_scope="ODI")}
    t20_ids = {item["document_id"] for item in db.list_retrieval_documents(format_scope="T20")}
    all_ids = {item["document_id"] for item in db.list_retrieval_documents()}

    assert odi_ids == {"doc-global", "doc-odi"}
    assert t20_ids == {"doc-global", "doc-t20"}
    assert all_ids == {"doc-global", "doc-odi", "doc-t20"}

    odi_hits = db.keyword_search("cricket", "ODI no-ball", format_scope="ODI")
    assert {item["document_id"] for item in odi_hits} <= odi_ids
    assert "doc-t20" not in {item["document_id"] for item in odi_hits}

    # Simulate deleting the ODI rulebook: an ODI request may retain global laws,
    # but must never fall back to a T20-only document.
    db.delete_document_metadata("doc-odi")
    odi_after_delete = {
        item["document_id"]
        for item in db.list_retrieval_documents(format_scope="ODI")
    }
    assert odi_after_delete == {"doc-global"}
    assert "doc-t20" not in odi_after_delete


def test_sql_semantic_guardrails():
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.services import dataset_store
    from backend.services.nl2sql import validate_sql

    allowed = {"matches", "deliveries"}
    original = dataset_store.allowed_table_names
    dataset_store.allowed_table_names = lambda: allowed
    try:
        valid_team_sql = (
            "SELECT winner AS team, COUNT(*) AS wins FROM matches "
            "WHERE winner IS NOT NULL GROUP BY winner ORDER BY wins DESC LIMIT 1"
        )
        assert "GROUP BY winner" in validate_sql(
            valid_team_sql, question="Which team won the most matches?"
        )

        wrong_team_sql = (
            "SELECT competition, COUNT(*) AS wins FROM matches "
            "GROUP BY competition ORDER BY wins DESC LIMIT 1"
        )
        with pytest.raises(ValueError, match="group match rows by.*winner"):
            validate_sql(wrong_team_sql, question="Which team won the most matches?")

        joined_match_count = (
            "SELECT COUNT(*) AS match_count FROM matches m "
            "JOIN deliveries d ON m.match_id=d.match_id"
        )
        with pytest.raises(ValueError, match=r"COUNT\(DISTINCT match_id\)"):
            validate_sql(joined_match_count, question="How many matches are in the dataset?")

        bad_batting_sql = (
            "SELECT batter, SUM(batter_runs) AS runs FROM deliveries "
            "WHERE is_wicket = FALSE GROUP BY batter"
        )
        with pytest.raises(ValueError, match="Do not exclude wicket deliveries"):
            validate_sql(bad_batting_sql, question="Who scored the most runs?")
    finally:
        dataset_store.allowed_table_names = original


def test_retrieval_searches_both_formats_separately(monkeypatch):
    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    pytest.importorskip("qdrant_client")

    from backend.agents import graph

    calls = []

    def fake_search(workspace_id, question, **kwargs):
        calls.append(kwargs["format_scope"])
        fmt = kwargs["format_scope"]
        return [{
            "document_id": f"doc-{fmt.lower()}",
            "filename": f"{fmt.lower()}-conditions.pdf",
            "page_number": 10,
            "section": "No ball",
            "content": f"{fmt} specific no-ball rule text",
            "fusion_score": 0.2,
            "format_scope": fmt,
        }]

    monkeypatch.setattr(graph, "hybrid_search", fake_search)
    sources = graph._retrieve(
        "Any rule that is different in T20 than ODI cricket?",
        "quick", "request-test", "all",
    )

    assert set(calls) == {"T20", "ODI"}
    assert {source["requested_format"] for source in sources} == {"T20", "ODI"}


def test_dependency_free_format_helpers():
    from backend.cricket_formats import (
        detect_requested_formats,
        infer_document_format,
        is_standard_overs_question,
        normalize_format_scope,
    )

    assert detect_requested_formats("Any difference between T20 and ODI?") == ["T20", "ODI"]
    assert detect_requested_formats("What rules apply in ODIs?") == ["ODI"]
    assert is_standard_overs_question("How many overs are there in T20 and ODI?")
    assert is_standard_overs_question("What is the over limit in ODI?")
    assert is_standard_overs_question("How many overs per side are allocated in T20Is?")
    assert detect_requested_formats("How many overs are there in T20Is?") == ["T20"]
    assert not is_standard_overs_question("How many overs did Bumrah bowl in T20?")
    assert infer_document_format("ICC MENS ONE-DAY INTERNATIONAL PLAYING CONDITIONS.pdf") == "ODI"
    assert infer_document_format("ICC MENS T20 WORLD CUP PLAYING CONDITIONS.pdf") == "T20"
    assert infer_document_format("MCC Laws of Cricket.pdf") == "ALL_FORMATS"
    assert normalize_format_scope("AUTO", "ODI Playing Conditions.pdf") == "ODI"


def test_one_time_legacy_filename_format_migration(tmp_path, monkeypatch):
    from backend import db
    from backend.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db.init_db()
    db.add_document(
        "legacy-t20", "cricket", "ICC MENS T20 WORLD CUP PLAYING CONDITIONS.pdf",
        str(tmp_path / "legacy.pdf"), "document", "ready", "legacy-hash", "all", "ALL_FORMATS",
    )
    db.add_chunks([{
        "chunk_id": "legacy-t20-chunk",
        "workspace_id": "cricket",
        "document_id": "legacy-t20",
        "filename": "ICC MENS T20 WORLD CUP PLAYING CONDITIONS.pdf",
        "page_number": 39,
        "section": "No ball not to count",
        "content": "A no ball shall not count as one of the over.",
        "dataset_scope": "all",
        "format_scope": "ALL_FORMATS",
    }])

    with db.connect() as con:
        con.execute(
            "DELETE FROM app_meta WHERE meta_key=?",
            ("infer_legacy_document_format_scope_v1",),
        )
    db.init_db()

    documents = db.list_documents("cricket")
    migrated = next(item for item in documents if item["document_id"] == "legacy-t20")
    assert migrated["format_scope"] == "T20"
    assert db.keyword_search("cricket", "no ball", format_scope="ODI") == []
    assert db.keyword_search("cricket", "no ball", format_scope="T20")
