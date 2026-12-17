"""Deterministic document page anchors built only from retrieved chunk metadata."""

from typing import Any


def build_page_anchors(
    documents: list[Any],
    page_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Build stable page/section citations without asking a model to invent them."""
    anchors: list[dict[str, Any]] = []
    positions: dict[tuple[str, int], int] = {}
    for document in documents:
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        filename = str(metadata.get("filename") or "Unknown source")
        raw_document_id = metadata.get("document_id")
        document_id = str(raw_document_id) if raw_document_id else ""
        try:
            page = int(metadata.get("page", 1))
        except (TypeError, ValueError):
            page = 1
        if page < 1:
            page = 1
        section_value = (
            metadata.get("section")
            or metadata.get("section_title")
            or metadata.get("heading")
        )
        section = " ".join(str(section_value).split())[:120] if section_value else None
        snippet = " ".join(str(document.page_content or "").split())
        if len(snippet) > 180:
            snippet = snippet[:177].rsplit(" ", 1)[0] + "..."
        dedupe_key = (document_id or filename, page)
        existing_index = positions.get(dedupe_key)
        if existing_index is not None:
            existing = anchors[existing_index]
            if section and not existing.get("section"):
                existing["section"] = section
            if snippet and (not existing.get("snippet") or len(snippet) > len(existing["snippet"])):
                existing["snippet"] = snippet
            continue

        anchor: dict[str, Any] = {
            "filename": filename,
            "page": page,
            "anchor_id": f"{document_id or filename}:{page}",
            "snippet": snippet,
        }
        if document_id:
            anchor["document_id"] = document_id
        total_pages = metadata.get("total_pages")
        if not isinstance(total_pages, int) or total_pages < page:
            total_pages = page_counts.get(document_id)
        if isinstance(total_pages, int) and total_pages >= page:
            anchor["total_pages"] = total_pages
        if section:
            anchor["section"] = section
        positions[dedupe_key] = len(anchors)
        anchors.append(anchor)
    return anchors
