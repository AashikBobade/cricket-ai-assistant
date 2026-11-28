from backend.services.chunking import chunk_markdown

def test_chunk_markdown_keeps_heading_context():
    chunks = chunk_markdown("# Batting\n\nVirat scored runs.\n\n# Bowling\n\nJasprit took wickets.")
    assert len(chunks) >= 2
    assert any("Section: Batting" in c["content"] for c in chunks)
    assert any("Section: Bowling" in c["content"] for c in chunks)
