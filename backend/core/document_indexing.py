"""
document_indexing.py
====================
Centralized chunk normalization and vector indexing.
"""
from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from hashlib import sha256
import time
import uuid

from backend.pdf_utils import load_document_pages_for_processing
from backend.rag.chunking import split_policy_documents
from backend.rag import config as rag_config
from backend.rag.logging_utils import log_event
from backend.rag.normalization import normalize_document_id, normalize_role
from backend.rag.filters import normalize_user_id
from backend.rag.qdrant_resilience import get_qdrant_resilience
from backend.rag.rag_cache_version import bump_vector_cache_version
from backend.rag.vector_adapter import expected_chunk_ids, get_vector_store_adapter, make_chunk_id
from backend.services.embedding_sync_service import current_embedding_version

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
INGESTION_NEAR_DUPLICATE_THRESHOLD = min(
    max(
        float(os.getenv("INGESTION_NEAR_DUPLICATE_THRESHOLD", str(max(0.95, rag_config.NEAR_DUPLICATE_SIMILARITY_THRESHOLD)))),
        0.80,
    ),
    0.999,
)


def _compact_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _normalized_text_key(value: str) -> str:
    return _compact_text(value).lower()


def _dedupe_repeated_sentences(text: str) -> tuple[str, int]:
    normalized = _compact_text(text)
    if not normalized:
        return "", 0

    sentences = [
        _compact_text(sentence)
        for sentence in _SENTENCE_SPLIT_RE.split(normalized)
        if _compact_text(sentence)
    ]
    if len(sentences) <= 1:
        return normalized, 0

    seen = set()
    kept = []
    removed = 0
    for sentence in sentences:
        key = _normalized_text_key(sentence)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(sentence)

    return " ".join(kept).strip(), removed


def _token_counter(value: str) -> Counter:
    return Counter(_TOKEN_RE.findall(_normalized_text_key(value)))


def _token_cosine_similarity(left_text: str, right_text: str) -> float:
    left = _token_counter(left_text)
    right = _token_counter(right_text)
    if not left or not right:
        return 0.0
    common_terms = set(left) & set(right)
    numerator = sum(left[term] * right[term] for term in common_terms)
    left_norm = math.sqrt(sum(count * count for count in left.values()))
    right_norm = math.sqrt(sum(count * count for count in right.values()))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return max(0.0, min(1.0, numerator / (left_norm * right_norm)))


def _chunk_page_number(chunk) -> int:
    metadata = getattr(chunk, "metadata", {}) or {}
    page_number = metadata.get("page_number")
    try:
        parsed_page_number = int(page_number)
        if parsed_page_number > 0:
            return parsed_page_number
    except (TypeError, ValueError):
        pass
    try:
        return int(metadata.get("page") or 0) + 1
    except (TypeError, ValueError):
        return 1


def _deduplicate_chunks_before_embedding(chunks, *, document_id: str):
    chunk_list = list(chunks or [])
    if not chunk_list:
        return []

    kept_chunks = []
    kept_texts = []
    seen_text_hashes = set()
    seen_page_hashes = set()
    removed_repeated_sentences = 0
    removed_exact_chunks = 0
    removed_duplicate_pages = 0
    removed_near_duplicates = 0
    removed_empty = 0

    for chunk in chunk_list:
        deduped_text, sentence_removed = _dedupe_repeated_sentences(getattr(chunk, "page_content", "") or "")
        removed_repeated_sentences += sentence_removed
        normalized_text = _normalized_text_key(deduped_text)
        if not normalized_text:
            removed_empty += 1
            continue

        text_hash = sha256(normalized_text.encode("utf-8")).hexdigest()
        if text_hash in seen_text_hashes:
            removed_exact_chunks += 1
            continue

        page_hash_key = (_chunk_page_number(chunk), text_hash)
        if page_hash_key in seen_page_hashes:
            removed_duplicate_pages += 1
            continue

        if any(
            _token_cosine_similarity(normalized_text, kept_text) >= INGESTION_NEAR_DUPLICATE_THRESHOLD
            for kept_text in kept_texts
        ):
            removed_near_duplicates += 1
            continue

        chunk.page_content = deduped_text
        kept_chunks.append(chunk)
        kept_texts.append(normalized_text)
        seen_text_hashes.add(text_hash)
        seen_page_hashes.add(page_hash_key)

    if not kept_chunks and chunk_list:
        fallback_chunk = chunk_list[0]
        fallback_chunk.page_content = _compact_text(getattr(fallback_chunk, "page_content", "") or "")
        if fallback_chunk.page_content:
            kept_chunks.append(fallback_chunk)

    removed_total = len(chunk_list) - len(kept_chunks)
    if removed_total or removed_repeated_sentences:
        log_event(
            "CHUNK_DEDUP",
            document_id=document_id,
            input_count=len(chunk_list),
            output_count=len(kept_chunks),
            removed_count=removed_total,
            removed_empty=removed_empty,
            removed_repeated_sentences=removed_repeated_sentences,
            removed_exact_chunks=removed_exact_chunks,
            removed_duplicate_pages=removed_duplicate_pages,
            removed_near_duplicates=removed_near_duplicates,
            similarity_threshold=INGESTION_NEAR_DUPLICATE_THRESHOLD,
        )
    return kept_chunks


def prepare_uploaded_documents(
    raw_documents,
    stored_document: dict,
    document_id: str,
    *,
    user_id: int,
    user_role: str,
    tenant_id: str = "default",
):
    normalized_role = normalize_role(user_role)
    scope = "company" if normalized_role in {"admin", "hr", "management"} else "personal"
    document_type = "policy" if scope == "company" else "user_upload"
    visibility = "company" if scope == "company" else "private"
    normalized_tenant = str(tenant_id or "default").strip() or "default"
    normalized_doc_id = str(document_id or "").strip()
    storage_path = str(
        stored_document.get("storage_path")
        or stored_document.get("stored_filename")
        or stored_document.get("local_path")
        or ""
    ).strip()
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    embedding_version = current_embedding_version()
    normalized_owner_id = str(user_id or "").strip()
    normalized_owner_user_id = normalize_user_id(user_id)
    if normalized_owner_user_id is None:
        normalized_owner_user_id = 0

    for page in raw_documents:
        metadata = page.metadata
        metadata["source"] = stored_document["stored_filename"]
        metadata["source_name"] = stored_document["original_filename"]
        metadata["original_filename"] = stored_document["original_filename"]
        metadata["filename"] = stored_document["stored_filename"]
        metadata["document_id"] = normalized_doc_id
        metadata["document_filename"] = stored_document["stored_filename"]
        metadata["local_source_path"] = stored_document.get("local_path") or ""
        metadata["storage_path"] = storage_path
        metadata["owner_id"] = normalized_owner_id
        metadata["owner_user_id"] = normalized_owner_user_id
        metadata["user_id"] = str(user_id or "").strip() if document_type == "user_upload" else ""
        metadata["uploaded_by"] = str(user_id or "").strip()
        metadata["tenant_id"] = normalized_tenant
        metadata["document_scope"] = scope
        metadata["scope"] = scope
        metadata["bucket_type"] = scope
        metadata["document_type"] = document_type
        metadata["visibility"] = visibility
        metadata["access"] = "employee"
        metadata["storage_backend"] = stored_document.get("storage_backend") or ""
        metadata["source_url"] = stored_document.get("public_url") or ""
        metadata["embedding_version"] = embedding_version
        metadata["created_at"] = metadata.get("created_at") or created_at
        page_number = metadata.get("page")
        metadata["page_number"] = page_number + 1 if isinstance(page_number, int) else None

    return raw_documents


def _normalize_chunk_metadata(chunk, target_document_id: str) -> None:
    metadata = chunk.metadata or {}
    metadata["document_id"] = normalize_document_id(metadata.get("document_id")) or target_document_id
    metadata["tenant_id"] = str(metadata.get("tenant_id") or "default").strip() or "default"
    effective_owner_id = str(
        metadata.get("owner_id")
        or metadata.get("owner_user_id")
        or metadata.get("uploaded_by")
        or metadata.get("user_id")
        or "0"
    ).strip()
    metadata["owner_id"] = effective_owner_id
    normalized_owner_user_id = normalize_user_id(metadata.get("owner_user_id") or effective_owner_id)
    metadata["owner_user_id"] = normalized_owner_user_id if normalized_owner_user_id is not None else 0
    metadata["user_id"] = str(metadata.get("user_id") or "").strip()
    metadata["uploaded_by"] = str(metadata.get("uploaded_by") or effective_owner_id or "0").strip()
    metadata["source_name"] = str(
        metadata.get("source_name")
        or metadata.get("original_filename")
        or metadata.get("source")
        or metadata.get("filename")
        or ""
    ).strip()
    metadata["original_filename"] = str(
        metadata.get("original_filename")
        or metadata.get("source_name")
        or metadata.get("source")
        or metadata.get("filename")
        or ""
    ).strip()
    document_type = str(metadata.get("document_type") or "").strip().lower()
    if document_type not in {"policy", "user_upload"}:
        document_type = "policy" if str(metadata.get("scope") or "").strip().lower() == "company" else "user_upload"
    scope = str(metadata.get("scope") or metadata.get("document_scope") or "").strip().lower()
    if scope not in {"company", "personal"}:
        scope = "company" if document_type == "policy" else "personal"
    metadata["document_scope"] = scope
    metadata["scope"] = scope
    metadata["bucket_type"] = str(metadata.get("bucket_type") or scope).strip().lower()
    metadata["document_type"] = document_type
    visibility = str(metadata.get("visibility") or "").strip().lower()
    if visibility not in {"company", "private"}:
        visibility = "company" if document_type == "policy" else "private"
    metadata["visibility"] = visibility
    metadata["access"] = str(metadata.get("access") or "employee").strip().lower() or "employee"
    metadata["storage_path"] = str(
        metadata.get("storage_path") or metadata.get("source") or metadata.get("filename") or ""
    ).strip()
    metadata["embedding_version"] = str(
        metadata.get("embedding_version") or current_embedding_version()
    ).strip()
    metadata["created_at"] = str(
        metadata.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ).strip()
    metadata["mime_type"] = str(metadata.get("mime_type") or "application/pdf").strip() or "application/pdf"

    page_value = metadata.get("page")
    if not isinstance(page_value, int):
        page_number = metadata.get("page_number")
        metadata["page"] = page_number - 1 if isinstance(page_number, int) and page_number > 0 else 0
    if not isinstance(metadata.get("page_number"), int):
        metadata["page_number"] = int(metadata.get("page") or 0) + 1

    chunk.metadata = metadata


def _delete_vectors_for_document(document_id: int | str) -> str:
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return normalized_document_id or ""

    try:
        get_qdrant_resilience().delete_by_document_id(normalized_document_id)
        log_event("VECTOR_DELETE_OK", document_id=normalized_document_id)
    except Exception as exc:
        logger.warning("_delete_vectors_for_document failed for %s: %s", normalized_document_id, exc)

    return normalized_document_id


def _verified_vector_entry_count(document_id: int | str) -> int:
    resilience = get_qdrant_resilience()
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return 0

    try:
        return int(resilience.count(normalized_document_id) or 0)
    except Exception as exc:
        logger.warning("_verified_vector_entry_count count failed for %s: %s", normalized_document_id, exc)
    return 0


def index_uploaded_document(raw_documents) -> int:
    started = time.perf_counter()
    request_id = str(uuid.uuid4())[:12]

    chunks = split_policy_documents(raw_documents)
    if not chunks:
        logger.warning("index_uploaded_document produced no chunks; aborting.")
        return 0

    target_document_id = normalize_document_id(chunks[0].metadata.get("document_id"))
    if not target_document_id:
        raise ValueError("index_uploaded_document requires document_id on the first chunk")

    chunks = _deduplicate_chunks_before_embedding(chunks, document_id=target_document_id)
    if not chunks:
        raise ValueError(f"Document {target_document_id} has no unique readable chunks after ingestion deduplication")

    log_event(
        "INDEXING_STARTED",
        document_id=target_document_id,
        chunk_count=len(chunks),
        request_id=request_id,
    )

    for chunk_index, chunk in enumerate(chunks):
        _normalize_chunk_metadata(chunk, target_document_id)
        chunk.metadata["chunk_index"] = chunk_index

    chunk_ids = [make_chunk_id(target_document_id, index) for index in range(len(chunks))]
    for chunk, chunk_id in zip(chunks, chunk_ids):
        chunk.metadata["chunk_id"] = chunk_id

    _delete_vectors_for_document(target_document_id)

    embed_started = time.perf_counter()
    try:
        adapter = get_vector_store_adapter()
        adapter.add_documents(
            chunks,
            ids=chunk_ids,
            document_id=target_document_id,
            batch_id=f"idx:{target_document_id}:{request_id}",
        )
        embed_ms = round((time.perf_counter() - embed_started) * 1000, 2)
        try:
            from backend.core.metrics import metrics_collector

            metrics_collector.record_embedding_batch(success=True, latency_ms=embed_ms)
        except Exception:
            pass
    except Exception:
        embed_ms = round((time.perf_counter() - embed_started) * 1000, 2)
        try:
            from backend.core.metrics import metrics_collector

            metrics_collector.record_embedding_batch(success=False, latency_ms=embed_ms)
        except Exception:
            pass
        raise

    resilience = get_qdrant_resilience()
    ok, found = resilience.verify_document_indexed(
        target_document_id,
        chunk_ids,
        max_attempts=3,
        delay_s=1.5,
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    if not ok:
        log_event(
            "INDEXING_VERIFICATION_FAILED",
            document_id=target_document_id,
            expected=len(chunk_ids),
            found=found,
            elapsed_ms=elapsed_ms,
            request_id=request_id,
        )
        raise RuntimeError(
            f"Vector verification failed for document {target_document_id}: "
            f"expected {len(chunk_ids)} chunks, confirmed {found}."
        )

    bump_vector_cache_version()
    log_event(
        "INDEXING_COMPLETE",
        document_id=target_document_id,
        chunk_count=len(chunks),
        verified_count=found,
        elapsed_ms=elapsed_ms,
        request_id=request_id,
    )

    try:
        from backend.core.metrics import metrics_collector

        metrics_collector.record_indexing_success(
            document_id=target_document_id,
            chunk_count=len(chunks),
            latency_ms=elapsed_ms,
        )
    except Exception:
        pass

    return len(chunks)


def delete_document_vectors(document_id: int | str) -> str:
    started = time.perf_counter()
    normalized_document_id = _delete_vectors_for_document(document_id)

    remaining = _verified_vector_entry_count(normalized_document_id)
    if remaining > 0:
        _delete_vectors_for_document(normalized_document_id)
        remaining = _verified_vector_entry_count(normalized_document_id)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    if remaining > 0:
        raise RuntimeError(
            f"Vector cleanup failed for document {normalized_document_id}: "
            f"{remaining} entries still present after retry."
        )

    bump_vector_cache_version()
    log_event("VECTOR_DELETED", document_id=normalized_document_id, elapsed_ms=elapsed_ms)
    return normalized_document_id


delete_document_embeddings = delete_document_vectors


__all__ = [
    "delete_document_embeddings",
    "delete_document_vectors",
    "expected_chunk_ids",
    "index_uploaded_document",
    "load_document_pages_for_processing",
    "make_chunk_id",
    "prepare_uploaded_documents",
    "_verified_vector_entry_count",
]
