import logging
import math
from concurrent.futures import ThreadPoolExecutor
import os

from backend.rag.normalization import normalize_document_id
from backend.rag.rag_query_models import page_number as resolved_page_number
from backend.services.document_service import get_document_by_id
from backend.services.storage_sync_service import resolve_document_urls
from backend.services.supabase_storage import create_signed_url
from backend.services.runtime_cache import TTLRuntimeCache, build_runtime_cache_key

try:
    from backend.rag.logging_utils import log_event
except Exception:  # pragma: no cover - logging must never break source payloads
    log_event = None


logger = logging.getLogger(__name__)
SIGNED_URL_TTL_SECONDS = 55 * 60
_SIGNED_URL_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(2, min(8, int(os.getenv("SIGNED_URL_WORKERS", "4"))))
)
_SIGNED_PREVIEW_CACHE = TTLRuntimeCache(
    ttl_seconds=SIGNED_URL_TTL_SECONDS,
    max_items=max(64, int(os.getenv("SIGNED_PREVIEW_CACHE_MAX_ITEMS", "1024"))),
)
SOURCE_REQUIRED_FIELDS = [
    "document_id",
    "document_name",
    "signed_url",
    "chunk_text",
]


def _safe_log_event(event: str, **payload):
    if log_event is None:
        return
    try:
        log_event(event, **payload)
    except Exception:
        logger.debug("Source payload log failed for %s", event, exc_info=True)


def _safe_float(value) -> float:
    try:
        numeric = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _safe_int_or_none(value):
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        return None
    return numeric


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _metadata(document) -> dict:
    return dict(getattr(document, "metadata", {}) or {})


def _source_dict(source) -> dict:
    if isinstance(source, dict):
        return dict(source)
    if isinstance(source, str):
        label = source.strip()
        return {"document_name": label, "source_name": label}
    return {}


def _chunk_id(metadata: dict) -> str:
    return str(
        metadata.get("chunk_id")
        or metadata.get("section_id")
        or metadata.get("chunkId")
        or ""
    ).strip()


def _chunk_text(document, metadata: dict) -> str:
    return str(
        getattr(document, "page_content", None)
        or metadata.get("chunk_text")
        or metadata.get("text")
        or metadata.get("page_content")
        or ""
    ).strip()


def _score(metadata: dict) -> float:
    for key in (
        "score",
        "final_score",
        "selection_score",
        "rerank_score",
        "cross_encoder_score",
        "combined_relevance",
        "vector_similarity",
        "confidence",
    ):
        if metadata.get(key) is not None:
            return _safe_float(metadata.get(key))
    return 0.0


def _source_id(document_id: str, chunk_id: str, page) -> str:
    if document_id and chunk_id:
        return f"{document_id}:{chunk_id}"
    if document_id and page is not None:
        return f"{document_id}:{page}"
    return document_id or ""


def _should_generate_signed_url(source: dict) -> bool:
    storage_backend = str(source.get("storage_backend") or "").strip().lower()
    storage_path = str(source.get("storage_path") or "").strip()
    existing_url = str(
        source.get("signed_url")
        or source.get("source_link")
        or source.get("preview_url")
        or source.get("url")
        or ""
    ).strip()
    if existing_url.startswith(("http://", "https://", "/documents/")):
        return False
    return bool(storage_path and storage_backend == "supabase")


def _signed_preview_cache_key(source: dict) -> str:
    return build_runtime_cache_key(
        document_id=str(source.get("document_id") or "").strip(),
        storage_path=str(source.get("storage_path") or "").strip(),
    )


def _apply_signed_url(source: dict, signed_url: str) -> dict:
    normalized = _source_dict(source)
    if signed_url:
        normalized["signed_url"] = signed_url
        normalized["source_link"] = signed_url
    else:
        normalized["signed_url"] = ""
    return normalized


def _ensure_signed_url(source: dict) -> dict:
    normalized = _source_dict(source)
    if not _should_generate_signed_url(normalized):
        return normalized

    storage_path = str(normalized.get("storage_path") or "").strip()
    try:
        signed_url = create_signed_url(
            storage_path,
            SIGNED_URL_TTL_SECONDS,
            document_id=str(normalized.get("document_id") or "").strip(),
        )
    except Exception:
        logger.warning(
            "SIGNED_URL_GENERATION_FAILED | document_id=%s storage_path=%s",
            normalized.get("document_id") or "",
            storage_path,
            exc_info=True,
        )
        normalized["signed_url"] = ""
        return normalized

    if not signed_url:
        logger.warning(
            "SIGNED_URL_GENERATION_FAILED | document_id=%s storage_path=%s",
            normalized.get("document_id") or "",
            storage_path,
        )
        normalized["signed_url"] = ""
        return normalized

    normalized["signed_url"] = signed_url
    normalized["source_link"] = signed_url
    _SIGNED_PREVIEW_CACHE.set(_signed_preview_cache_key(normalized), {"signed_url": signed_url})
    _safe_log_event(
        "SIGNED_URL_GENERATED",
        document_id=str(normalized.get("document_id") or ""),
        storage_path=storage_path,
        expires_in=SIGNED_URL_TTL_SECONDS,
    )
    return normalized


def _ensure_signed_urls_batch(sources: list[dict[str, object]]) -> list[dict[str, object]]:
    normalized_sources = [dict(source or {}) for source in sources or []]
    pending_by_key = {}

    for source in normalized_sources:
        if not _should_generate_signed_url(source):
            continue
        cache_key = _signed_preview_cache_key(source)
        cached_preview = _SIGNED_PREVIEW_CACHE.get(cache_key)
        if isinstance(cached_preview, dict) and cached_preview.get("signed_url"):
            source.update(_apply_signed_url(source, str(cached_preview.get("signed_url") or "")))
            continue
        if cache_key in pending_by_key:
            continue

        storage_path = str(source.get("storage_path") or "").strip()
        document_id = str(source.get("document_id") or "").strip()
        pending_by_key[cache_key] = _SIGNED_URL_EXECUTOR.submit(
            create_signed_url,
            storage_path,
            SIGNED_URL_TTL_SECONDS,
            document_id=document_id,
        )

    resolved_by_key = {}
    for cache_key, future in pending_by_key.items():
        try:
            signed_url = str(future.result(timeout=30) or "")
        except Exception:
            signed_url = ""
            logger.warning("SIGNED_URL_BATCH_FAILED", exc_info=True)
        resolved_by_key[cache_key] = signed_url
        if signed_url:
            _SIGNED_PREVIEW_CACHE.set(cache_key, {"signed_url": signed_url})

    for source in normalized_sources:
        if not _should_generate_signed_url(source):
            continue
        cache_key = _signed_preview_cache_key(source)
        signed_url = resolved_by_key.get(cache_key)
        if signed_url is not None:
            source.update(_apply_signed_url(source, signed_url))

    return normalized_sources


def validate_source(source):
    return all(
        source.get(field) not in [None, "", []]
        for field in SOURCE_REQUIRED_FIELDS
    )


def _normalize_source_for_response(source, *, citation_index: int | None = None, ensure_signed: bool = True) -> dict:
    normalized = _source_dict(source)
    document_id = str(normalized.get("document_id") or "").strip()
    document_name = str(
        normalized.get("document_name")
        or normalized.get("source_name")
        or normalized.get("name")
        or ""
    ).strip()
    chunk_id = str(normalized.get("chunk_id") or "").strip()
    page = normalized.get("page_number")
    if page is None:
        page = normalized.get("page")
    page = _safe_int_or_none(page)
    source_id = str(normalized.get("source_id") or "").strip()
    if not source_id:
        source_id = _source_id(document_id, chunk_id, page)

    normalized.update(
        {
            "source_id": source_id,
            "document_id": document_id,
            "document_name": document_name,
            "source_name": str(normalized.get("source_name") or document_name).strip(),
            "storage_path": str(normalized.get("storage_path") or "").strip(),
            "signed_url": str(
                normalized.get("signed_url")
                or normalized.get("signedUrl")
                or normalized.get("source_link")
                or normalized.get("sourceLink")
                or normalized.get("preview_url")
                or normalized.get("url")
                or normalized.get("file_url")
                or normalized.get("fileUrl")
                or ""
            ).strip(),
            "chunk_id": chunk_id,
            "chunk_text": str(normalized.get("chunk_text") or "").strip(),
            "page_number": page,
            "page": page,
            "score": _safe_float(normalized.get("score")),
            "citation_index": _safe_int(
                citation_index
                if citation_index is not None
                else normalized.get("citation_index") or 0,
            ),
        }
    )
    if not normalized["signed_url"] and document_id:
        local_document_url = f"/documents/{document_id}/file"
        normalized["signed_url"] = local_document_url
        normalized["source_link"] = local_document_url
        normalized["preview_url"] = local_document_url
    return _ensure_signed_url(normalized) if ensure_signed else normalized


def prepare_source_payload(source, *, citation_index: int | None = None, log_created: bool = True):
    prepared = _normalize_source_for_response(source, citation_index=citation_index)
    if not validate_source(prepared):
        missing_fields = [
            field
            for field in SOURCE_REQUIRED_FIELDS
            if prepared.get(field) in [None, "", []]
        ]
        _safe_log_event(
            "SOURCE_VALIDATION_FAILED",
            document_id=str(prepared.get("document_id") or ""),
            source_id=str(prepared.get("source_id") or ""),
            chunk_id=str(prepared.get("chunk_id") or ""),
            missing_fields=missing_fields,
        )
        return None

    if log_created:
        _safe_log_event(
            "SOURCE_PAYLOAD_CREATED",
            document_id=str(prepared.get("document_id") or ""),
            source_id=str(prepared.get("source_id") or ""),
            chunk_id=str(prepared.get("chunk_id") or ""),
            citation_index=int(prepared.get("citation_index") or 0),
        )
    return prepared


def source_payload_dedupe_key(source, *, fallback_index: int = 0) -> tuple[str, str]:
    document_key = str(
        source.get("document_id")
        or source.get("document_name")
        or source.get("source_name")
        or fallback_index
    ).strip()
    chunk_key = str(source.get("chunk_id") or "").strip()
    if not chunk_key:
        page = source.get("page_number") if source.get("page_number") is not None else source.get("page")
        chunk_key = f"page:{page}" if page is not None else str(source.get("source_id") or fallback_index).strip()
    return document_key, chunk_key


def prepare_source_payloads(sources) -> list[dict[str, object]]:
    prepared_sources = []
    seen_keys = set()

    for index, source in enumerate(sources or [], start=1):
        prepared = _normalize_source_for_response(
            source,
            citation_index=len(prepared_sources) + 1,
            ensure_signed=False,
        )

        dedupe_key = source_payload_dedupe_key(prepared, fallback_index=index)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        prepared["citation_index"] = len(prepared_sources) + 1
        prepared_sources.append(prepared)

    # Retrieval responses use the local document endpoint. Supabase signed URLs
    # are generated lazily by the document-open route instead of during ranking.
    validated_sources = []

    for prepared in prepared_sources:
        if not validate_source(prepared):
            missing_fields = [
                field
                for field in SOURCE_REQUIRED_FIELDS
                if prepared.get(field) in [None, "", []]
            ]
            _safe_log_event(
                "SOURCE_VALIDATION_FAILED",
                document_id=str(prepared.get("document_id") or ""),
                source_id=str(prepared.get("source_id") or ""),
                chunk_id=str(prepared.get("chunk_id") or ""),
                missing_fields=missing_fields,
            )
            continue

        prepared["citation_index"] = len(validated_sources) + 1
        _safe_log_event(
            "SOURCE_PAYLOAD_CREATED",
            document_id=str(prepared.get("document_id") or ""),
            source_id=str(prepared.get("source_id") or ""),
            chunk_id=str(prepared.get("chunk_id") or ""),
            citation_index=int(prepared.get("citation_index") or 0),
        )
        validated_sources.append(prepared)

    return validated_sources


def _normalized_scope(document_record=None, metadata: dict | None = None) -> str:
    metadata = metadata or {}
    scope = str(
        metadata.get("scope")
        or getattr(document_record, "scope", None)
        or ""
    ).strip().lower()
    if scope in {"company", "personal"}:
        return scope
    document_type = str(
        metadata.get("document_type")
        or getattr(document_record, "document_type", None)
        or ""
    ).strip().lower()
    return "company" if document_type == "policy" else "personal"


def build_citation_payload(
    document=None,
    *,
    document_record=None,
    highlighted_pdf_path: str = "",
    highlight_boxes=None,
):
    metadata = getattr(document, "metadata", {}) or {}
    if document_record is None:
        normalized_lookup_id = normalize_document_id(metadata.get("document_id"))
        if normalized_lookup_id:
            try:
                document_record = get_document_by_id(normalized_lookup_id)
            except Exception:
                document_record = None
    urls = resolve_document_urls(
        document_record,
        source_link=str(
            metadata.get("signed_url")
            or metadata.get("source_link")
            or metadata.get("source_url")
            or metadata.get("url")
            or getattr(document_record, "url", None)
            or ""
        ).strip(),
        fallback_filename=str(
            metadata.get("storage_path")
            or metadata.get("stored_filename")
            or metadata.get("filename")
            or metadata.get("source")
            or metadata.get("source_name")
            or ""
        ).strip(),
    )
    normalized_document_id = normalize_document_id(
        metadata.get("document_id") or getattr(document_record, "id", "")
    )
    page = resolved_page_number(document) if document is not None else None
    chunk_id = _chunk_id(metadata)
    chunk_text = _chunk_text(document, metadata)
    source_name = str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("filename")
        or metadata.get("source")
        or getattr(document_record, "original_filename", None)
        or getattr(document_record, "filename", None)
        or ""
    ).strip()
    source_id = _source_id(normalized_document_id, chunk_id, page)
    bucket_source = str(
        getattr(document_record, "bucket_type", None)
        or ("company" if _normalized_scope(document_record, metadata) == "company" else "personal")
    ).strip().lower()
    storage_backend = str(
        metadata.get("storage_backend")
        or getattr(document_record, "storage_backend", None)
        or ("supabase" if urls["storage_path"] and str(urls.get("signed_url") or "").startswith("http") else "local")
    ).strip().lower()
    if not storage_backend:
        storage_backend = "local"
    mime_type = str(
        metadata.get("mime_type")
        or getattr(document_record, "mime_type", None)
        or "application/pdf"
    ).strip() or "application/pdf"
    file_url = f"/documents/{normalized_document_id}/file" if normalized_document_id else urls["preview_url"]

    citation = {
        "document_name": source_name,
        "document_id": normalized_document_id,
        "source_id": source_id,
        "page_number": page,
        "page": page,
        "source_name": source_name,
        "signed_url": urls["signed_url"],
        "preview_url": urls["preview_url"],
        "url": file_url,
        "mime_type": mime_type,
        "bucket_source": bucket_source,
        "scope": _normalized_scope(document_record, metadata),
        "storage_backend": storage_backend,
        "storage_path": urls["storage_path"],
        "highlighted_pdf_path": highlighted_pdf_path or urls["preview_url"],
        "highlight_boxes": list(highlight_boxes or []),
        "source_link": urls["signed_url"],
        "file_url": file_url,
        "chunk_id": chunk_id,
        "chunk_text": chunk_text,
        "score": _score(metadata),
        "citation_index": 0,
        "matched_intents": list(metadata.get("matched_intents") or []),
        "confidence": metadata.get("confidence") or metadata.get("final_document_score") or metadata.get("final_score"),
        "coverage_summary": metadata.get("coverage_summary") or "",
        "page_references": list(metadata.get("page_references") or ([] if page is None else [page])),
        "intent_coverage_score": metadata.get("intent_coverage_score"),
    }
    return _ensure_signed_url(citation)


def build_source_entry(document=None, *, document_record=None, citation_index: int = 0):
    citation = build_citation_payload(document, document_record=document_record)
    page = citation.get("page_number")
    line = (
        f"{citation['source_name']} - Page {page}"
        if citation.get("source_name") and page is not None
        else citation.get("source_name") or ""
    )
    return {
        **citation,
        "page": page,
        "line": line,
        "citation_index": _safe_int(citation_index or citation.get("citation_index") or 0),
    }
