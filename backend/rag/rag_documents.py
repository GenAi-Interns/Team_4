import json
import math
from pathlib import Path

from sqlalchemy.orm import Session

from backend.pdf_utils import create_highlighted_pdf
from backend.services.citation_sync_service import (
    build_citation_payload,
    build_source_entry,
    prepare_source_payloads,
)
from backend.services.document_runtime_cache import (
    get_cached_document_by_filename,
    get_cached_document_by_id,
    get_cached_document_by_original_filename,
    get_cached_documents_by_ids,
)
from backend.services.document_service import (
    get_document_by_filename,
    get_document_by_id,
    get_document_by_original_filename,
    get_documents_by_ids,
)

from .logging_utils import logger
from .normalization import normalize_document_id, source_name
from .rag_query_models import page_number


def document_record_for_result(document, db: Session | None = None, record_map=None):
    if not document:
        return None

    try:
        document_id = normalize_document_id(document.metadata.get("document_id"))
        if record_map and document_id in record_map:
            return record_map[document_id]

        if document_id:
            record = get_cached_document_by_id(document_id)
            if record:
                return record
            record = get_document_by_id(document_id, db=db)
            if record:
                return record

        source = document.metadata.get("source")
        if source:
            resolved_name = Path(source).name
            return (
                get_cached_document_by_filename(resolved_name)
                or get_cached_document_by_original_filename(resolved_name)
                or get_document_by_filename(resolved_name, db=db)
                or get_document_by_original_filename(resolved_name, db=db)
            )
    except Exception:
        logger.exception("Could not resolve document metadata for query result.")

    return None


def document_record_map(documents, db: Session | None = None):
    document_ids = {
        normalize_document_id(document.metadata.get("document_id"))
        for document in documents or []
        if document
    }
    document_ids.discard("")
    if not document_ids:
        return {}

    try:
        cached_map = get_cached_documents_by_ids(document_ids)
        if len(cached_map) == len(document_ids):
            return cached_map
        if db is None:
            return cached_map
        db_map = get_documents_by_ids(document_ids, db=db)
        if db_map:
            merged_map = dict(cached_map)
            merged_map.update(db_map)
            return merged_map
        return cached_map
    except Exception:
        logger.exception("Could not bulk-load document metadata for query results.")
        return {}


def resolved_document_name(document, document_record=None):
    if document_record and document_record.original_filename:
        return document_record.original_filename
    if not document:
        return None
    return document.metadata.get("source_name") or source_name(document.metadata.get("source"))


def resolved_source_link(document, document_record=None):
    if document_record and document_record.url:
        return document_record.url
    if not document:
        return None
    return document.metadata.get("source_url") or None


def document_details(document, db: Session | None = None):
    return document_details_with_options(document, db=db, with_highlight=True)


def _safe_float(value) -> float:
    try:
        numeric = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _source_display_page(document) -> int | None:
    return page_number(document) if document else None


def _source_ranking_key(document, *, index: int) -> tuple[float, float, int]:
    metadata = getattr(document, "metadata", {}) or {}
    rerank_score = metadata.get("final_score", metadata.get("selection_score", metadata.get("rerank_score", metadata.get("cross_encoder_score"))))
    score = metadata.get("score", metadata.get("final_score", metadata.get("combined_relevance", metadata.get("cross_encoder_score", 0.0))))
    return (
        _safe_float(rerank_score) if rerank_score is not None else -1.0,
        _safe_float(score),
        -int(index),
    )


def _ranked_source_entries(documents, db: Session | None = None):
    if not documents:
        return []

    record_map = document_record_map(documents, db=db)
    ranked_sources = {}
    input_count = 0

    for index, document in enumerate(documents or []):
        input_count += 1
        document_record = document_record_for_result(document, db=db, record_map=record_map)
        source_entry = build_source_entry(document, document_record=document_record)
        document_name = str(source_entry.get("source_name") or "").strip()
        page = source_entry.get("page_number")
        if not document_name:
            continue

        document_id = normalize_document_id(source_entry.get("document_id") or getattr(document_record, "id", ""))
        chunk_id = str(source_entry.get("chunk_id") or "").strip()
        source_key = (
            document_id or document_name,
            chunk_id or (f"page:{page}" if page is not None else str(index)),
        )
        candidate = {
            **source_entry,
            "document": document,
            "page": page,
            "line": source_entry.get("line") or (f"{document_name} - Page {page}" if page is not None else document_name),
            "ranking_key": _source_ranking_key(document, index=index),
            "pages": [page] if page is not None else [],
            "page_references": sorted(
                {
                    *[
                        item
                        for item in (source_entry.get("page_references") or [])
                        if isinstance(item, int)
                    ],
                    *([page] if isinstance(page, int) else []),
                }
            ),
            "matched_intents": list(source_entry.get("matched_intents") or []),
            "chunk_id": chunk_id,
            "chunk_ids": [chunk_id] if chunk_id else [],
        }
        existing_candidate = ranked_sources.get(source_key)
        if existing_candidate is None or candidate["ranking_key"] > existing_candidate["ranking_key"]:
            if existing_candidate is not None:
                candidate["pages"] = sorted(
                    {
                        *[item for item in existing_candidate.get("pages", []) if item is not None],
                        *[item for item in candidate.get("pages", []) if item is not None],
                    }
                )
                candidate["chunk_ids"] = sorted(
                    {
                        *[item for item in existing_candidate.get("chunk_ids", []) if item],
                        *[item for item in candidate.get("chunk_ids", []) if item],
                    }
                )
                candidate["matched_intents"] = sorted(
                    {
                        *[item for item in existing_candidate.get("matched_intents", []) if item],
                        *[item for item in candidate.get("matched_intents", []) if item],
                    }
                )
                candidate["page_references"] = sorted(
                    {
                        *[item for item in existing_candidate.get("page_references", []) if isinstance(item, int)],
                        *[item for item in candidate.get("page_references", []) if isinstance(item, int)],
                    }
                )
            ranked_sources[source_key] = candidate
        elif existing_candidate is not None:
            pages = set(existing_candidate.get("pages") or [])
            if page is not None:
                pages.add(page)
            existing_candidate["pages"] = sorted(item for item in pages if item is not None)
            page_references = set(existing_candidate.get("page_references") or [])
            for item in source_entry.get("page_references") or []:
                if isinstance(item, int):
                    page_references.add(item)
            if isinstance(page, int):
                page_references.add(page)
            existing_candidate["page_references"] = sorted(page_references)
            existing_candidate["matched_intents"] = sorted(
                {
                    *[item for item in existing_candidate.get("matched_intents", []) if item],
                    *[item for item in source_entry.get("matched_intents", []) if item],
                }
            )
            chunk_id = str(source_entry.get("chunk_id") or (getattr(document, "metadata", {}) or {}).get("chunk_id") or "").strip()
            if chunk_id:
                existing_candidate["chunk_ids"] = sorted({*(existing_candidate.get("chunk_ids") or []), chunk_id})

    ranked = sorted(ranked_sources.values(), key=lambda item: item["ranking_key"], reverse=True)
    if input_count != len(ranked):
        from .logging_utils import log_event

        log_event(
            "SOURCE_DEDUP",
            input_chunk_count=input_count,
            output_source_count=len(ranked),
            dedupe_key="document_id,chunk_id",
        )
    return ranked


def _public_source_entry(source_entry: dict) -> dict:
    return {
        key: value
        for key, value in dict(source_entry or {}).items()
        if key not in {"document", "ranking_key"}
    }


def document_details_with_options(document, db: Session | None = None, with_highlight: bool = True):
    if not document:
        empty_citation = build_citation_payload(None, document_record=None)
        return {
            **empty_citation,
            "highlighted_pdf_path": None,
            "highlight_boxes": [],
        }

    document_record = document_record_for_result(document, db=db)
    highlighted_pdf_path, highlight_boxes = None, []
    if with_highlight:
        try:
            highlight_source = (
                getattr(document_record, "local_source_path", None)
                or (getattr(document, "metadata", {}) or {}).get("local_source_path")
                or (getattr(document, "metadata", {}) or {}).get("storage_path")
                or (getattr(document, "metadata", {}) or {}).get("source")
                or ""
            )
            highlighted_pdf_path, highlight_boxes = create_highlighted_pdf(
                highlight_source,
                document.metadata.get("page", 0),
                document.page_content,
            )
        except Exception:
            highlighted_pdf_path, highlight_boxes = None, []

    citation = build_citation_payload(
        document,
        document_record=document_record,
        highlighted_pdf_path=highlighted_pdf_path or "",
        highlight_boxes=highlight_boxes,
    )
    if not citation.get("highlighted_pdf_path"):
        citation["highlighted_pdf_path"] = citation.get("preview_url") or citation.get("signed_url")
    return citation


def sources_payload(documents, db: Session | None = None):
    ranked_sources = _ranked_source_entries(documents, db=db)
    if not ranked_sources:
        return []
    return prepare_source_payloads(_public_source_entry(source) for source in ranked_sources)


def response_headers(details, sources):
    return {
        "X-Document-Name": details.get("document_name") or details.get("source_name") or "",
        "X-Document-Id": str(details.get("document_id") or ""),
        "X-Page-Number": str(details.get("page_number") or ""),
        "X-Highlighted-Pdf-Path": details.get("highlighted_pdf_path") or "",
        "X-Source-Link": details.get("source_link") or "",
        "X-Highlight-Boxes": json.dumps(details.get("highlight_boxes") or []),
        "X-Sources": json.dumps([_public_source_entry(source) for source in (sources or [])]),
    }
