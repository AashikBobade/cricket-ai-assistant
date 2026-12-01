"""Document extraction with Docling page/section provenance retained."""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("cricket.ingestion")

SUPPORTED_DOCUMENTS = {
    ".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".txt", ".rst", ".odt"
}


def _plain_text(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [{"text": text, "page_number": None, "section": "Document", "kind": "text"}]


def extract_document_items(path: Path) -> list[dict[str, Any]]:
    """Extract content blocks and preserve the page number supplied by Docling.

    A fallback Markdown export is used only when structured iteration produces no usable
    blocks. It is deliberately labelled as having unavailable page provenance.
    """
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".rst", ".html", ".htm"}:
        return _plain_text(path)

    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            "Docling is not installed. Activate .venv and install requirements-docling.txt."
        ) from exc

    converter = DocumentConverter()
    result = converter.convert(str(path))
    document = result.document
    extracted: list[dict[str, Any]] = []
    current_section = "Document"
    section_stack: list[str] = []

    try:
        for item, level in document.iterate_items(traverse_pictures=True):
            label = str(getattr(item, "label", "") or "").lower()
            compact_label = label.replace("_", "").replace("-", "").replace(" ", "")
            text_value = getattr(item, "text", None)

            if not text_value and "table" in label:
                to_frame = getattr(item, "export_to_dataframe", None)
                if callable(to_frame):
                    try:
                        table_frame = to_frame(doc=document)
                        text_value = table_frame.to_markdown(index=False)
                    except Exception:
                        logger.debug("Docling table dataframe export failed", exc_info=True)

            if not text_value:
                exporter = getattr(item, "export_to_markdown", None)
                if callable(exporter):
                    try:
                        text_value = exporter(doc=document)
                    except TypeError:
                        try:
                            text_value = exporter(document)
                        except Exception:
                            logger.debug("Docling item Markdown export failed", exc_info=True)
                    except Exception:
                        logger.debug("Docling item Markdown export failed", exc_info=True)

            text_value = str(text_value or "").strip()
            if not text_value:
                continue

            if "sectionheader" in compact_label or compact_label.endswith("title") or compact_label == "title":
                try:
                    depth = max(1, int(level))
                except (TypeError, ValueError):
                    depth = 1
                section_stack = section_stack[: depth - 1]
                section_stack.append(text_value[:180])
                current_section = " › ".join(section_stack)[:360]

            provenance = getattr(item, "prov", None) or []
            page_number = None
            if provenance:
                page_number = getattr(provenance[0], "page_no", None)

            extracted.append({
                "text": text_value,
                "page_number": int(page_number) if page_number is not None else None,
                "section": current_section,
                "kind": label or "text",
            })
    except Exception:
        logger.exception("DOCLING_STRUCTURED_ITERATION_FAILED path=%s", path.name)

    if not extracted:
        markdown = document.export_to_markdown()
        if markdown.strip():
            extracted = [{
                "text": markdown,
                "page_number": None,
                "section": "Document (page provenance unavailable)",
                "kind": "markdown_fallback",
            }]
            logger.warning("DOCLING_MARKDOWN_FALLBACK path=%s page_provenance=unavailable", path.name)

    known_pages = sorted({item["page_number"] for item in extracted if item.get("page_number") is not None})
    logger.info(
        "DOCLING_EXTRACTION_COMPLETE filename=%s blocks=%s pages_with_provenance=%s",
        path.name, len(extracted), len(known_pages),
    )
    return extracted


def extract_document(path: Path) -> str:
    """Backward-compatible flattened text export."""
    return "\n\n".join(item["text"] for item in extract_document_items(path))
