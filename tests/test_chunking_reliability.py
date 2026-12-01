"""Regression tests for bounded, retrieval-friendly document chunks."""

from __future__ import annotations


def test_unbroken_extracted_text_is_hard_limited_by_characters(monkeypatch):
    from backend.config import settings
    from backend.services.chunking import _split_text

    monkeypatch.setattr(settings, "chunk_max_chars", 400)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 40)

    parts = _split_text("x" * 1200, max_words=450, overlap=70)

    assert len(parts) == 3
    assert all(len(part) <= 400 for part in parts)


def test_chunking_keeps_section_and_page_provenance_with_a_bounded_body(monkeypatch):
    from backend.config import settings
    from backend.services.chunking import chunk_items

    monkeypatch.setattr(settings, "chunk_max_chars", 400)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 40)
    chunks = chunk_items([
        {"section": "Clause heading", "page_number": 12, "text": "word " * 250},
    ])

    assert len(chunks) > 1
    assert all(chunk["section"] == "Clause heading" for chunk in chunks)
    assert all(chunk["page_number"] == 12 for chunk in chunks)
    assert all(len(chunk["content"].split("\n\n", 1)[1]) <= 400 for chunk in chunks)


def test_table_of_contents_navigation_is_not_indexed_as_evidence():
    from backend.services.chunking import chunk_items

    chunks = chunk_items([
        {
            "section": "Contents",
            "page_number": 2,
            "text": "Introduction ........ 1\nRules ........ 7\nAppendix ........ 20",
        },
    ])

    assert chunks == []
