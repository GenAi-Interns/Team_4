"""
vector_adapter.py
=================
Qdrant vector-store adapter.

All I/O routes through QdrantResilience (retry + circuit-breaker + rate-limit).

Key guarantees
--------------
• Chunk IDs are deterministic:  str(uuid5(NAMESPACE_DNS, f"{doc_id}_{index}"))
  → upsert is safe to retry without duplicates.
• Each chunk's payload is validated before insertion (document_id MUST be set).
• Embeddings are generated in micro-batches of EMBED_BATCH_SIZE to avoid OOM.
• After every Qdrant upsert batch the adapter logs progress; full verification
  is done by the caller via QdrantResilience.verify_document_indexed().
• NO unfiltered global search is ever executed.
"""
from __future__ import annotations

import logging
import math
import os
import time
import uuid
from hashlib import sha256
from functools import lru_cache
from typing import Iterable

from langchain_core.documents import Document
from qdrant_client.models import FieldCondition, Filter, MatchValue

from backend.rag.filters import normalize_user_id
from backend.rag.logging_utils import log_event
from backend.rag.qdrant_resilience import get_qdrant_resilience

logger = logging.getLogger(__name__)

# Embed EMBED_BATCH_SIZE chunks per call — avoids single huge embedding request
EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "25"))
QUERY_EMBEDDING_CACHE_SIZE: int = int(os.getenv("QUERY_EMBEDDING_CACHE_SIZE", "512"))


def _normalize_embedding_text(text: str) -> str:
    return " ".join(str(text or "").split()).strip()


@lru_cache(maxsize=QUERY_EMBEDDING_CACHE_SIZE)
def _cached_query_embedding(question: str) -> tuple[float, ...]:
    from backend.rag.vector_runtime import get_embeddings

    normalized_question = _normalize_embedding_text(question)
    return tuple(get_embeddings().embed_query(normalized_question))


@lru_cache(maxsize=4096)
def _cached_text_embedding(text: str) -> tuple[float, ...]:
    from backend.rag.vector_runtime import get_embeddings

    normalized_text = _normalize_embedding_text(text)
    if not normalized_text:
        return ()
    return tuple(get_embeddings().embed_query(normalized_text))


def _cosine_similarity(left_vector, right_vector) -> float:
    if not left_vector or not right_vector or len(left_vector) != len(right_vector):
        return 0.0

    numerator = sum(float(left) * float(right) for left, right in zip(left_vector, right_vector))
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left_vector))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right_vector))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return max(0.0, min(1.0, numerator / (left_norm * right_norm)))


def semantic_similarity(question: str, text: str) -> float:
    normalized_question = _normalize_embedding_text(question)
    normalized_text = _normalize_embedding_text(text)
    if not normalized_question or not normalized_text:
        return 0.0
    return _cosine_similarity(
        _cached_query_embedding(normalized_question),
        _cached_text_embedding(normalized_text),
    )


def text_similarity(left_text: str, right_text: str) -> float:
    normalized_left = _normalize_embedding_text(left_text)
    normalized_right = _normalize_embedding_text(right_text)
    if not normalized_left or not normalized_right:
        return 0.0
    return _cosine_similarity(
        _cached_text_embedding(normalized_left),
        _cached_text_embedding(normalized_right),
    )


# ─────────────────────────── chunk ID helpers ─────────────────────────────────

def make_chunk_id(document_id: str, chunk_index: int) -> str:
    """
    Deterministic, idempotent UUID for a chunk.

    Derived from  f"{document_id}_{chunk_index}"  via uuid5(NAMESPACE_DNS, …).
    Re-indexing the same document produces the same IDs → upsert is idempotent.
    """
    raw = f"{str(document_id).strip()}_{int(chunk_index)}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw))


def expected_chunk_ids(document_id: str, chunk_count: int) -> list[str]:
    """Return the full list of expected chunk IDs for a document."""
    return [make_chunk_id(document_id, i) for i in range(chunk_count)]


# ─────────────────────────── payload validation ───────────────────────────────

CANONICAL_PAYLOAD_FIELDS = (
    "document_id",
    "tenant_id",
    "scope",
    "visibility",
    "bucket_type",
    "document_type",
    "owner_id",
    "owner_user_id",
    "uploaded_by",
    "source_name",
    "document_name",
    "original_filename",
    "storage_path",
    "page",
    "page_number",
    "chunk_index",
    "chunk_fingerprint",
    "embedding_version",
    "created_at",
)
CANONICAL_TEXT_FIELD = "text"
CANONICAL_CHUNK_TEXT_FIELD = "chunk_text"
LEGACY_PAYLOAD_ALIASES = frozenset(
    {
        "source",
        "source_url",
        "document_scope",
        "user_id",
        "uploaded_by_user",
        "filename_alias",
    }
)
_REQUIRED_PAYLOAD_FIELDS = (
    *CANONICAL_PAYLOAD_FIELDS,
    "text",
    "chunk_text",
)


def _metadata_value(metadata: dict, *keys, default: object = ""):
    for key in keys:
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return default


def _metadata_int(metadata: dict, *keys, default: int = 0) -> int:
    for key in keys:
        value = metadata.get(key)
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return int(default)


def _normalize_scope(metadata: dict) -> str:
    scope = str(_metadata_value(metadata, "scope", "document_scope", "bucket_type", default="")).strip().lower()
    if scope in {"company", "personal"}:
        return scope
    document_type = str(_metadata_value(metadata, "document_type", default="")).strip().lower()
    if document_type == "user_upload":
        return "personal"
    return "company"


def _normalize_document_type(metadata: dict, *, scope: str) -> str:
    document_type = str(_metadata_value(metadata, "document_type", default="")).strip().lower()
    if document_type in {"policy", "user_upload"}:
        return document_type
    return "policy" if scope == "company" else "user_upload"


def _normalize_visibility(metadata: dict, *, scope: str, document_type: str) -> str:
    visibility = str(_metadata_value(metadata, "visibility", default="")).strip().lower()
    if visibility in {"company", "private"}:
        return visibility
    if document_type == "policy" or scope == "company":
        return "company"
    return "private"


def chunk_fingerprint(*, document_id: str, page: int, chunk_index: int, text: str) -> str:
    normalized_text = _normalize_embedding_text(text).lower()
    raw = f"{str(document_id or '').strip()}:{int(page or 0)}:{int(chunk_index or 0)}:{normalized_text}"
    return sha256(raw.encode("utf-8")).hexdigest()


def normalize_qdrant_payload(
    metadata: dict,
    *,
    page_content: str,
    default_chunk_index: int,
    document_id: str = "",
) -> dict[str, object]:
    """Return the only payload shape allowed to be inserted into Qdrant."""
    md = dict(metadata or {})
    raw_document_id = str(_metadata_value(md, "document_id", default=document_id)).strip()
    normalized_document_id = int(raw_document_id) if raw_document_id.isdigit() else raw_document_id
    scope = _normalize_scope(md)
    document_type = _normalize_document_type(md, scope=scope)
    visibility = _normalize_visibility(md, scope=scope, document_type=document_type)
    page_number = _metadata_int(md, "page_number", default=_metadata_int(md, "page", default=0) + 1)
    if page_number <= 0:
        page_number = 1
    chunk_index = _metadata_int(md, "chunk_index", default=default_chunk_index)
    if chunk_index < 0:
        chunk_index = default_chunk_index
    created_at = str(_metadata_value(md, "created_at", default="")).strip()
    if not created_at:
        created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    source_name = str(
        _metadata_value(md, "source_name", "original_filename", "source", "filename", default="")
    ).strip()
    owner_id = str(
        _metadata_value(md, "owner_user_id", "owner_id", "uploaded_by", "user_id", default="0")
    ).strip() or "0"
    owner_user_id = normalize_user_id(owner_id)
    if owner_user_id is None:
        owner_user_id = 0
    chunk_text = str(page_content or "")

    payload = {
        "document_id": normalized_document_id,
        "tenant_id": str(_metadata_value(md, "tenant_id", default="default")).strip() or "default",
        "scope": scope,
        "visibility": visibility,
        "bucket_type": str(_metadata_value(md, "bucket_type", default=scope)).strip().lower() or scope,
        "document_type": document_type,
        "owner_id": owner_id,
        "owner_user_id": owner_user_id,
        "uploaded_by": str(
            _metadata_value(md, "uploaded_by", "uploaded_by_user", "owner_id", "owner_user_id", "user_id", default=owner_id)
        ).strip() or owner_id,
        "source_name": source_name,
        "document_name": source_name,
        "original_filename": str(
            _metadata_value(md, "original_filename", "source_name", "source", "filename_alias", "filename", default="")
        ).strip(),
        "storage_path": str(
            _metadata_value(md, "storage_path", "document_filename", "filename", "source", default="")
        ).strip(),
        "page": page_number,
        "page_number": page_number,
        "chunk_index": chunk_index,
        "chunk_fingerprint": chunk_fingerprint(
            document_id=normalized_document_id,
            page=page_number,
            chunk_index=chunk_index,
            text=chunk_text,
        ),
        "embedding_version": str(_metadata_value(md, "embedding_version", default="")).strip(),
        "created_at": created_at,
        CANONICAL_TEXT_FIELD: chunk_text,
        CANONICAL_CHUNK_TEXT_FIELD: chunk_text,
    }
    return payload


def validate_chunk_payload(md: dict) -> None:
    """
    Raise ValueError if required metadata fields are missing or empty.

    Called before inserting into Qdrant to enforce schema completeness.
    """
    for field in _REQUIRED_PAYLOAD_FIELDS:
        value = md.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            log_event(
                "PAYLOAD_INVALID",
                missing_field=field,
                document_id=str(md.get("document_id") or "").strip(),
                chunk_index=md.get("chunk_index"),
                payload_keys=sorted(str(key) for key in md.keys()),
            )
            raise ValueError(
                f"[PAYLOAD_INVALID] chunk is missing required field '{field}'. "
                f"Document insertion rejected. metadata_keys={list(md.keys())}"
            )
    legacy_keys = sorted(str(key) for key in md.keys() if str(key) in LEGACY_PAYLOAD_ALIASES)
    if legacy_keys:
        log_event(
            "PAYLOAD_INVALID",
            reason="legacy_aliases_present",
            document_id=str(md.get("document_id") or "").strip(),
            chunk_index=md.get("chunk_index"),
            legacy_keys=legacy_keys,
        )
        raise ValueError(
            f"[PAYLOAD_INVALID] legacy payload aliases are not allowed in Qdrant payloads: {legacy_keys}"
        )
    if not isinstance(md.get("owner_user_id"), int):
        log_event(
            "PAYLOAD_INVALID",
            reason="owner_user_id_not_integer",
            document_id=str(md.get("document_id") or "").strip(),
            chunk_index=md.get("chunk_index"),
            owner_user_id=md.get("owner_user_id"),
        )
        raise ValueError("[PAYLOAD_INVALID] owner_user_id must be an integer.")


def _normalize_filter_match_value(key: str, value):
    normalized_key = str(key or "").strip()
    if normalized_key in {"document_id", "owner_user_id"}:
        normalized_user_id = normalize_user_id(value)
        if normalized_user_id is None:
            if normalized_key == "document_id":
                return str(value or "").strip()
            raise ValueError("owner_user_id Qdrant filter value must be an integer")
        return normalized_user_id
    return value


def _validate_filter_payload_types(filter_payload) -> None:
    if filter_payload is None:
        return
    if isinstance(filter_payload, dict):
        if str(filter_payload.get("key") or "") == "owner_user_id" and isinstance(filter_payload.get("match"), dict):
            value = filter_payload["match"].get("value")
            if not isinstance(value, int):
                raise ValueError("owner_user_id Qdrant filter value must be an integer")
        for nested in filter_payload.values():
            _validate_filter_payload_types(nested)
    elif isinstance(filter_payload, list):
        for item in filter_payload:
            _validate_filter_payload_types(item)


def _build_qdrant_conditions(raw_conditions) -> list:
    conditions = []

    if isinstance(raw_conditions, list):
        for condition in raw_conditions:
            built = _build_qdrant_condition(condition)
            if built is not None:
                conditions.append(built)
        return conditions

    built = _build_qdrant_condition(raw_conditions)
    if built is not None:
        conditions.append(built)
    return conditions


def _build_qdrant_condition(raw_condition):
    if raw_condition is None:
        return None

    if isinstance(raw_condition, (FieldCondition, Filter)):
        return raw_condition

    if not isinstance(raw_condition, dict):
        return None

    if "key" in raw_condition and "match" in raw_condition:
        key = str(raw_condition.get("key"))
        raw_value = (raw_condition.get("match") or {}).get("value")
        raw_value = _normalize_filter_match_value(key, raw_value)
        normalized_value = raw_value if isinstance(raw_value, int) else str(raw_value).strip() if raw_value is not None else ""
        if not normalized_value:
            return None
        return FieldCondition(
            key=key,
            match=MatchValue(value=normalized_value),
        )

    native_filter = {}
    for filter_key, source_key in (("must", "must"), ("should", "should"), ("must_not", "must_not")):
        built_conditions = _build_qdrant_conditions(raw_condition.get(source_key))
        if built_conditions:
            native_filter[filter_key] = built_conditions

    for filter_key, source_key in (("must", "$and"), ("should", "$or")):
        built_conditions = _build_qdrant_conditions(raw_condition.get(source_key))
        if built_conditions:
            native_filter[filter_key] = native_filter.get(filter_key, []) + built_conditions

    if native_filter:
        return Filter(**native_filter)

    must_conditions = []
    for key, value in raw_condition.items():
        if str(key).startswith("$"):
            continue

        raw_value = value.get("$eq") if isinstance(value, dict) and "$eq" in value else value
        raw_value = _normalize_filter_match_value(str(key), raw_value)
        normalized_value = raw_value if isinstance(raw_value, int) else str(raw_value).strip() if raw_value is not None else ""
        if not normalized_value:
            continue

        must_conditions.append(
            FieldCondition(
                key=str(key),
                match=MatchValue(value=normalized_value),
            )
        )

    if must_conditions:
        return Filter(must=must_conditions)

    return None


def _extract_filter_match_value(filter_payload, target_key: str) -> str:
    if isinstance(filter_payload, dict):
        if str(filter_payload.get("key") or "") == target_key and isinstance(filter_payload.get("match"), dict):
            raw_value = filter_payload["match"].get("value")
            return str(raw_value).strip() if raw_value is not None else ""
        for nested in filter_payload.values():
            found_value = _extract_filter_match_value(nested, target_key)
            if found_value:
                return found_value
    elif isinstance(filter_payload, list):
        for item in filter_payload:
            found_value = _extract_filter_match_value(item, target_key)
            if found_value:
                return found_value
    return ""


def _resolved_visibility(payload: dict) -> str:
    normalized_visibility = str(payload.get("visibility") or "").strip().lower()
    if normalized_visibility in {"private", "company"}:
        return normalized_visibility

    normalized_document_type = str(payload.get("document_type") or "").strip().lower()
    if normalized_document_type == "policy":
        return "company"
    if normalized_document_type == "user_upload":
        return "private"
    return ""


# ─────────────────────────── base adapter ────────────────────────────────────

class BaseVectorStoreAdapter:
    backend_name = "base"

    def count(self) -> int:
        raise NotImplementedError

    def similarity_search_with_score(self, question: str, *, k: int, filter_payload=None):
        raise NotImplementedError

    def add_documents(self, documents: list[Document], *, ids: list[str]):
        raise NotImplementedError

    def delete_document(self, document_id: str):
        raise NotImplementedError


# ─────────────────────────── Qdrant adapter ──────────────────────────────────

class QdrantVectorStoreAdapter(BaseVectorStoreAdapter):
    backend_name = "qdrant"

    def __init__(self) -> None:
        self._rs = get_qdrant_resilience()

    # ── count ──────────────────────────────────────────────────────────────
    def count(self) -> int:
        return self._rs.count()

    # ── similarity search ─────────────────────────────────────────────────
    def similarity_search_with_score(
        self,
        question: str,
        *,
        k: int,
        filter_payload=None,
        allow_unfiltered: bool = False,
    ):
        # ------------------------------------------------------------------
        # Build a strongly-typed Qdrant Filter.
        # An absent or empty filter is an error — callers must always pass
        # at least a document_id or tenant_id condition.
        # ------------------------------------------------------------------
        if not filter_payload and not allow_unfiltered:
            log_event(
                "VECTOR_SEARCH_ABORTED",
                reason="no_filter_provided",
                detail="Refusing unfiltered search to prevent cross-document leakage.",
                k=k,
            )
            return []

        query_filter = None
        if filter_payload:
            try:
                _validate_filter_payload_types(filter_payload)
            except ValueError as exc:
                log_event(
                    "INVALID_QDRANT_FILTER_SCHEMA",
                    reason=str(exc),
                    filter_payload=filter_payload,
                )
                return []
            built_filter = _build_qdrant_condition(filter_payload)
            if isinstance(built_filter, FieldCondition):
                query_filter = Filter(must=[built_filter])
            else:
                query_filter = built_filter

        if filter_payload and query_filter is None:
            log_event(
                "VECTOR_SEARCH_ABORTED",
                reason="filter_produced_no_conditions",
                filter_payload=filter_payload,
                k=k,
            )
            return []

        # Log applied document_id for debugging
        applied_doc_id = _extract_filter_match_value(filter_payload, "document_id")
        logger.debug(
            "[VECTOR_SEARCH] filter_document_id=%s filtered=%s k=%d",
            applied_doc_id,
            bool(query_filter),
            k,
        )

        query_embedding = list(_cached_query_embedding(question))
        hits = self._rs.search(
            query_embedding,
            k=k,
            query_filter=query_filter,
            document_id=applied_doc_id or "",
            allow_unfiltered=allow_unfiltered,
            payload_fields=[*CANONICAL_PAYLOAD_FIELDS, CANONICAL_TEXT_FIELD, CANONICAL_CHUNK_TEXT_FIELD],
        )

        docs_and_scores: list[tuple[Document, float]] = []
        retrieved_doc_ids: list[str] = []

        for hit in hits or []:
            payload = hit.payload or {}
            payload_scope = str(payload.get("scope") or "").strip().lower()
            payload_owner = str(payload.get("owner_id") or payload.get("owner_user_id") or payload.get("uploaded_by") or "").strip()
            if not payload_scope:
                logger.warning(
                    "[SCOPE_VIOLATION_BLOCKED] query_scope=%s chunk_scope=%s owner=%s",
                    _extract_filter_match_value(filter_payload, "scope") or "unknown",
                    payload_scope,
                    payload_owner,
                )
                continue
            if payload_scope == "personal" and not payload_owner:
                logger.warning(
                    "[SCOPE_VIOLATION_BLOCKED] query_scope=%s chunk_scope=%s owner=%s",
                    _extract_filter_match_value(filter_payload, "scope") or "unknown",
                    payload_scope,
                    payload_owner,
                )
                continue
            doc_id  = str(payload.get("document_id") or "").strip()
            page_number = payload.get("page_number")
            page_index = int(page_number) - 1 if isinstance(page_number, int) and int(page_number) > 0 else None
            retrieved_doc_ids.append(doc_id)
            metadata = {
                "document_id":    doc_id,
                "tenant_id":      str(payload.get("tenant_id") or ""),
                "page":           page_index,
                "page_number":    payload.get("page_number"),
                "chunk_index":    payload.get("chunk_index"),
                "score":          hit.score,
                "text":           payload.get("text"),
                "chunk_text":     payload.get("chunk_text") or payload.get("text"),
                "owner_user_id":  str(payload.get("owner_user_id") or payload.get("uploaded_by") or ""),
                "owner_id":       str(payload.get("owner_id") or payload.get("owner_user_id") or payload.get("uploaded_by") or ""),
                "uploaded_by":    str(payload.get("uploaded_by") or ""),
                "visibility":     str(payload.get("visibility") or ""),
                "document_type":   str(payload.get("document_type") or ""),
                "source_name":    str(payload.get("source_name") or ""),
                "document_name":  str(payload.get("document_name") or payload.get("source_name") or ""),
                "original_filename": str(payload.get("original_filename") or ""),
                "chunk_id":       str(getattr(hit, "id", "") or ""),
                "scope":          str(payload.get("scope") or ""),
                "bucket_type":    str(payload.get("bucket_type") or ""),
                "storage_path":   str(payload.get("storage_path") or ""),
                "embedding_version": str(payload.get("embedding_version") or ""),
                "created_at":     str(payload.get("created_at") or ""),
            }
            docs_and_scores.append(
                (Document(page_content=str(payload.get("text") or ""), metadata=metadata), hit.score)
            )

        log_event(
            "VECTOR_SEARCH_RESULTS",
            applied_document_id=applied_doc_id,
            retrieved_count=len(docs_and_scores),
            retrieved_document_ids=retrieved_doc_ids,
            fallback_triggered=bool(allow_unfiltered and not filter_payload),
            k=k,
        )
        return docs_and_scores

    # ── add_documents ─────────────────────────────────────────────────────
    def add_documents(
        self,
        documents: list[Document],
        *,
        ids: list[str],
        document_id: str = "",
        batch_id: str = "",
    ) -> list[str]:
        """
        Embed *documents* and upsert into Qdrant.

        IDs in *ids* must already be the deterministic chunk UUIDs produced by
        make_chunk_id().  Returns the list of point IDs actually upserted.

        Raises ValueError on payload schema violations.
        Raises RuntimeError on unrecoverable Qdrant failure.
        """
        from backend.rag.vector_runtime import get_embeddings
        from qdrant_client.models import PointStruct

        if not documents:
            return []

        # 1. Normalize and validate payload schema for every chunk up-front.
        normalized_payloads: list[dict[str, object]] = []
        filtered_documents: list[Document] = []
        filtered_ids: list[str] = []
        seen_fingerprints = set()
        for index, doc in enumerate(documents):
            md = doc.metadata or {}
            payload = normalize_qdrant_payload(
                md,
                page_content=doc.page_content,
                default_chunk_index=index,
                document_id=document_id,
            )
            validate_chunk_payload(payload)
            fingerprint = str(payload.get("chunk_fingerprint") or "").strip()
            if fingerprint and (
                fingerprint in seen_fingerprints
                or self._rs.payload_value_exists("chunk_fingerprint", fingerprint, document_id=document_id)
            ):
                log_event(
                    "DUPLICATE_EMBEDDING_SKIPPED",
                    document_id=str(payload.get("document_id") or document_id or ""),
                    page=payload.get("page"),
                    chunk_index=payload.get("chunk_index"),
                    chunk_fingerprint=fingerprint,
                    batch_id=batch_id,
                )
                continue
            if fingerprint:
                seen_fingerprints.add(fingerprint)
            filtered_documents.append(doc)
            filtered_ids.append(ids[index] if index < len(ids or []) else "")
            normalized_payloads.append(payload)

        documents = filtered_documents
        ids = filtered_ids
        if not documents:
            log_event(
                "VECTOR_UPSERT_SKIPPED",
                document_id=document_id,
                reason="all_chunks_duplicate",
                batch_id=batch_id,
            )
            return []

        embeddings_model = get_embeddings()
        texts = [doc.page_content for doc in documents]

        # 2. Embed in micro-batches
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch_texts = texts[i : i + EMBED_BATCH_SIZE]
            all_embeddings.extend(embeddings_model.embed_documents(batch_texts))
            log_event(
                "EMBED_BATCH_DONE",
                document_id=document_id,
                batch_start=i,
                batch_end=i + len(batch_texts),
                total=len(texts),
            )

        # 3. Build PointStructs
        points: list[PointStruct] = []
        used_ids: list[str] = []

        for i, (doc, doc_id, embedding, payload) in enumerate(zip(documents, ids, all_embeddings, normalized_payloads)):
            # Ensure canonical ID format
            pt_id = str(doc_id).strip()
            try:
                uuid.UUID(pt_id)
            except ValueError:
                pt_id = make_chunk_id(
                    str(payload.get("document_id") or document_id or "unknown"),
                    int(payload.get("chunk_index") or i),
                )
            points.append(PointStruct(id=pt_id, vector=embedding, payload=payload))
            used_ids.append(pt_id)

        # 4. Upsert through resilience layer (batched, retried)
        self._rs.upsert(points, document_id=document_id, batch_id=batch_id)

        log_event(
            "VECTOR_UPSERT_COMPLETE",
            document_id=document_id,
            total_points=len(points),
            batch_id=batch_id,
        )
        return used_ids

    # ── delete ────────────────────────────────────────────────────────────
    def delete_document(self, document_id: str) -> None:
        self._rs.delete_by_document_id(document_id)


# ─────────────────────────── factory ─────────────────────────────────────────

def get_vector_store_adapter() -> QdrantVectorStoreAdapter:
    """Return the Qdrant adapter (only Qdrant is supported in this environment)."""
    return QdrantVectorStoreAdapter()
