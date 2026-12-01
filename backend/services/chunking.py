import re
import uuid
from typing import Any

from backend.config import settings


def _safe_cut(text: str, start: int, limit: int) -> int:
    """Choose a readable cut point without ever exceeding the character limit."""
    end = min(start + limit, len(text))
    if end == len(text):
        return end
    window = text[start:end]
    candidates = [
        window.rfind("\n\n"), window.rfind(". "), window.rfind("! "),
        window.rfind("? "), window.rfind("; "), window.rfind(", "), window.rfind(" "),
    ]
    cut = max(candidates)
    # A cut near the start gives an unhelpful tiny chunk; a hard limit is safer
    # for long table rows and malformed extraction output.
    return end if cut < max(80, limit // 3) else start + cut + 1


def _split_long_block(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = _safe_cut(text, start, max_chars)
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        next_start = max(end - overlap_chars, start + 1)
        # Start the overlap on a word boundary where possible.
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start
    return chunks


def _split_text(text: str, max_words: int, overlap: int) -> list[str]:
    """Split by paragraphs first, with a strict character cap as a backstop."""
    del max_words, overlap  # Retained in the signature for compatibility with callers.
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    max_chars = max(400, settings.chunk_max_chars)
    overlap_chars = min(max(0, settings.chunk_overlap_chars), max_chars // 3)
    paragraphs = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n+", cleaned)]
    paragraphs = [part for part in paragraphs if part]
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_split_long_block(paragraph, max_chars, overlap_chars))
            continue
        candidate = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            chunks.append(buffer)
            buffer = paragraph
    if buffer:
        chunks.append(buffer)
    return chunks


def _is_navigation_only(section: str, text: str) -> bool:
    """Exclude table-of-contents blocks that would otherwise dominate keyword hits."""
    label = re.sub(r"\s+", " ", section).strip().casefold()
    if label not in {"contents", "table of contents"}:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    dotted_lines = sum(1 for line in lines if re.search(r"(?:\.{3,}|…)", line))
    return len(lines) >= 3 and dotted_lines / len(lines) >= 0.5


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
        if _is_navigation_only(section, text):
            continue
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
