from __future__ import annotations

from hashlib import sha1
from typing import Iterable

from backend.services.citation_sync_service import prepare_source_payloads, source_payload_dedupe_key

from .logging_utils import log_event
from .normalization import normalize_document_id


def _metadata(document) -> dict:
    return dict(getattr(document, "metadata", {}) or {})


def _document_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()


def _source_name(metadata: dict) -> str:
    return str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or metadata.get("source")
        or "Unknown source"
    ).strip() or "Unknown source"


def _chunk_id(metadata: dict) -> str:
    return str(metadata.get("chunk_id") or metadata.get("section_id") or metadata.get("chunkId") or "").strip()


def _display_page(metadata: dict):
    if metadata.get("page_number") is not None:
        return metadata.get("page_number")
    page = metadata.get("page")
    if isinstance(page, int):
        return page + 1
    return page


def _retrieval_channel(metadata: dict, fallback: str) -> str:
    explicit_channel = str(metadata.get("retrieval_channel") or "").strip()
    if explicit_channel:
        return explicit_channel
    channels = [str(channel or "").strip() for channel in (metadata.get("retrieval_channels") or ()) if str(channel or "").strip()]
    if channels:
        return ",".join(channels)
    return fallback


def _score(metadata: dict) -> float:
    for key in (
        "final_context_score",
        "final_score",
        "selection_score",
        "rerank_score",
        "score",
        "combined_relevance",
        "vector_similarity",
        "confidence",
    ):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def provenance_id_for_document(document, *, index: int, retrieval_channel: str = "final_context") -> str:
    metadata = _metadata(document)
    stable_parts = [
        normalize_document_id(metadata.get("document_id")),
        _source_name(metadata),
        str(_display_page(metadata) or ""),
        _chunk_id(metadata),
        _retrieval_channel(metadata, retrieval_channel),
        _document_text(document)[:240],
    ]
    digest = sha1("|".join(stable_parts).encode("utf-8")).hexdigest()[:16]
    return f"prov-{index}-{digest}"


def assign_final_context_provenance(documents, *, retrieval_channel: str = "final_context") -> list:
    assigned_documents = []
    for index, document in enumerate(documents or [], start=1):
        if document is None:
            continue
        metadata = _metadata(document)
        metadata.setdefault(
            "provenance_id",
            provenance_id_for_document(document, index=index, retrieval_channel=retrieval_channel),
        )
        metadata.setdefault("retrieval_channel", _retrieval_channel(metadata, retrieval_channel))
        document.metadata = metadata
        assigned_documents.append(document)
    return assigned_documents


def freeze_final_context_sources(
    documents,
    *,
    retrieval_channel: str = "final_context",
    max_sources: int | None = None,
) -> list[dict[str, object]]:
    frozen_sources = []
    seen_keys = set()
    assigned_documents = assign_final_context_provenance(documents, retrieval_channel=retrieval_channel)

    for index, document in enumerate(assigned_documents, start=1):
        metadata = _metadata(document)
        document_id = normalize_document_id(metadata.get("document_id"))
        source_name = _source_name(metadata)
        chunk_id = _chunk_id(metadata)
        page = _display_page(metadata)
        provenance_id = str(metadata.get("provenance_id") or provenance_id_for_document(document, index=index, retrieval_channel=retrieval_channel))
        source = {
            "provenance_id": provenance_id,
            "document_id": document_id,
            "document_name": source_name,
            "source_name": source_name,
            "page": page,
            "page_number": page,
            "raw_page": metadata.get("page"),
            "chunk_id": chunk_id,
            "chunk_text": _document_text(document),
            "retrieval_channel": _retrieval_channel(metadata, retrieval_channel),
            "retrieval_channels": list(metadata.get("retrieval_channels") or []),
            "source_id": f"{document_id}:{chunk_id}" if document_id and chunk_id else provenance_id,
            "score": _score(metadata),
            "storage_backend": str(metadata.get("storage_backend") or "local").strip().lower() or "local",
            "storage_path": str(metadata.get("storage_path") or metadata.get("source") or "").strip(),
            "source_link": str(metadata.get("source_link") or metadata.get("source_url") or metadata.get("url") or "").strip(),
            "signed_url": str(metadata.get("signed_url") or "").strip(),
            "preview_url": str(metadata.get("preview_url") or "").strip(),
            "file_url": str(metadata.get("file_url") or (f"/documents/{document_id}/file" if document_id else "")).strip(),
            "mime_type": str(metadata.get("mime_type") or "application/pdf").strip() or "application/pdf",
            "bucket_source": str(metadata.get("bucket_source") or metadata.get("bucket_type") or "").strip(),
            "scope": str(metadata.get("scope") or metadata.get("document_scope") or "").strip(),
            "matched_intents": list(metadata.get("matched_intents") or []),
            "confidence": metadata.get("confidence") or metadata.get("final_document_score") or metadata.get("final_score"),
            "coverage_summary": str(metadata.get("coverage_summary") or "").strip(),
            "page_references": list(metadata.get("page_references") or ([] if page is None else [page])),
            "intent_coverage_score": metadata.get("intent_coverage_score"),
        }
        dedupe_key = source_payload_dedupe_key(source, fallback_index=index)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        frozen_sources.append(source)
        if max_sources is not None and len(frozen_sources) >= max(0, int(max_sources)):
            break

    return frozen_sources


def source_lines_from_sources(sources: Iterable[dict[str, object]]) -> list[str]:
    lines = []
    for source in sources or []:
        source_name = str(source.get("source_name") or source.get("document_name") or "").strip()
        page = source.get("page_number") if source.get("page_number") is not None else source.get("page")
        if not source_name:
            continue
        lines.append(f"{source_name} - Page {page}" if page is not None else source_name)
    return lines


def _source_identity(source: dict[str, object], *, fallback_index: int = 0) -> tuple[str, str]:
    prepared_key = source_payload_dedupe_key(source, fallback_index=fallback_index)
    return str(prepared_key[0] or "").strip(), str(prepared_key[1] or "").strip()


def _source_document_ids(sources) -> list[str]:
    return [str((source or {}).get("document_id") or "").strip() for source in sources or []]


def _source_chunk_ids(sources) -> list[str]:
    return [str((source or {}).get("chunk_id") or "").strip() for source in sources or []]


def validate_displayed_sources(
    final_context_sources,
    displayed_sources,
    *,
    question: str = "",
    max_sources: int | None = None,
) -> tuple[list[dict[str, object]], bool]:
    context_sources = [dict(source or {}) for source in final_context_sources or []]
    prepared_context_sources = prepare_source_payloads(context_sources)
    if max_sources is not None:
        prepared_context_sources = prepared_context_sources[: max(0, int(max_sources))]

    prepared_displayed_sources = prepare_source_payloads(displayed_sources or [])
    if max_sources is not None:
        prepared_displayed_sources = prepared_displayed_sources[: max(0, int(max_sources))]

    context_by_identity = {
        _source_identity(source, fallback_index=index): source
        for index, source in enumerate(prepared_context_sources, start=1)
    }
    context_provenance_ids = {
        str(source.get("provenance_id") or "").strip()
        for source in prepared_context_sources
        if str(source.get("provenance_id") or "").strip()
    }

    validation_passed = bool(prepared_displayed_sources) or not prepared_context_sources
    mismatch_reasons = []
    for index, displayed_source in enumerate(prepared_displayed_sources, start=1):
        identity = _source_identity(displayed_source, fallback_index=index)
        context_source = context_by_identity.get(identity)
        displayed_provenance_id = str(displayed_source.get("provenance_id") or "").strip()
        if context_source is None:
            validation_passed = False
            mismatch_reasons.append("source_not_in_final_context")
            continue
        if displayed_provenance_id and displayed_provenance_id not in context_provenance_ids:
            validation_passed = False
            mismatch_reasons.append("provenance_id_not_in_final_context")
            continue
        if str(displayed_source.get("document_id") or "").strip() != str(context_source.get("document_id") or "").strip():
            validation_passed = False
            mismatch_reasons.append("document_id_mismatch")

    if not prepared_displayed_sources and prepared_context_sources:
        validation_passed = False
        mismatch_reasons.append("displayed_sources_empty")

    diagnostics = {
        "question": str(question or "")[:200],
        "final_context_chunk_ids": _source_chunk_ids(prepared_context_sources),
        "final_context_document_ids": _source_document_ids(prepared_context_sources),
        "displayed_source_document_ids": _source_document_ids(prepared_displayed_sources),
        "source_validation_passed": validation_passed,
    }
    if not validation_passed:
        log_event(
            "SOURCE_ATTRIBUTION_MISMATCH",
            **diagnostics,
            mismatch_reasons=sorted(set(mismatch_reasons)),
        )
    log_event("SOURCE_ATTRIBUTION_VALIDATION", **diagnostics)

    if validation_passed:
        return prepared_displayed_sources, True
    return prepared_context_sources, False


def merge_context_sources(*source_groups, max_sources: int | None = None) -> list[dict[str, object]]:
    merged_sources = []
    seen_keys = set()
    for sources in source_groups:
        for index, source in enumerate(sources or [], start=1):
            normalized_source = dict(source or {})
            dedupe_key = _source_identity(normalized_source, fallback_index=index)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            merged_sources.append(normalized_source)
            if max_sources is not None and len(merged_sources) >= max(0, int(max_sources)):
                return merged_sources
    return merged_sources
