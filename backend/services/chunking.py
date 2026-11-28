import re
import uuid
from typing import Any

from backend.config import settings


def _split_text(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chunk extracted Docling items without losing page and section provenance."""
    max_words = settings.chunk_words
    overlap = settings.chunk_overlap_words
    chunks: list[dict[str, Any]] = []
    grouped: dict[tuple[int | None, str], list[str]] = {}
    order: list[tuple[int | None, str]] = []

    for item in items:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        page = item.get("page_number")
        section = str(item.get("section") or "Document")
        key = (int(page) if page is not None else None, section)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(text)

    for page, section in order:
        content = "\n\n".join(grouped[(page, section)])
        for part in _split_text(content, max_words, overlap):
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "content": f"Section: {section}\nPage: {page if page is not None else 'unknown'}\n\n{part}",
                "section": section,
                "page_number": page,
            })
    return chunks


def chunk_markdown(text: str) -> list[dict[str, Any]]:
    """Fallback for Markdown/TXT; headings become section labels."""
    current_heading = "Document"
    items: list[dict[str, Any]] = []
    buffer: list[str] = []
    for line in text.replace("\r\n", "\n").splitlines():
        match = re.match(r"^#{1,6}\s+(.+)$", line)
        if match:
            if buffer:
                items.append({"text": "\n".join(buffer), "section": current_heading})
                buffer = []
            current_heading = match.group(1).strip()
        else:
            buffer.append(line)
    if buffer:
        items.append({"text": "\n".join(buffer), "section": current_heading})
    return chunk_items(items)
