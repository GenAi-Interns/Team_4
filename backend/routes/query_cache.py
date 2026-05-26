import hashlib
import json
import logging
import re
import time
from contextvars import copy_context

from backend.core import document_details_with_options, log_event, response_headers, retrieve_documents
from backend.models import User
from backend.rag import config as rag_config
from backend.rag.cache_utils import should_bypass_cache_for_question
from backend.rag.context_compression import compress_context_for_question, estimate_tokens
from backend.rag.logging_utils import get_request_context, set_request_context
from backend.rag.query_normalizer import normalize_query_for_retrieval
from backend.rag.question_utils import split_questions
from backend.rag.source_provenance import freeze_final_context_sources, merge_context_sources, source_lines_from_sources
from backend.services.document_service import document_access_allowed, get_access_levels
from backend.services.runtime_cache import TTLRuntimeCache, build_runtime_cache_key

from .query_support import context_has_meaningful_text, format_context_for_llm, normalize_context_text, selected_context_payload

logger = logging.getLogger(__name__)

QUERY_EXECUTION_CACHE = TTLRuntimeCache(
    ttl_seconds=rag_config.QUERY_RESULT_CACHE_TTL_SECONDS,
    max_items=rag_config.QUERY_RESULT_CACHE_MAX_ITEMS,
)
POLL_RESPONSE_CACHE = TTLRuntimeCache(
    ttl_seconds=rag_config.POLL_RESPONSE_CACHE_TTL_SECONDS,
    max_items=rag_config.QUERY_RESULT_CACHE_MAX_ITEMS,
)


def _safe_log_event(event_name: str, **payload):
    try:
        log_event(event_name, **payload)
    except Exception as exc:
        logger.warning("log_event failed for %s: %s", event_name, exc)


def _query_hash_text(value: str) -> str:
    normalized = " ".join(str(value or "").split()).strip().lower()
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _normalized_retrieval_query_once(question: str) -> str:
    raw_question = str(question or "")
    query_hash = _query_hash_text(raw_question)
    request_context = get_request_context()
    cache = request_context.get("normalized_query_cache")
    if not isinstance(cache, dict):
        cache = {}
        set_request_context(normalized_query_cache=cache)

    if query_hash in cache:
        return str(cache.get(query_hash) or raw_question)

    normalized_query = normalize_query_for_retrieval(raw_question).retrieval_text or raw_question
    cache[query_hash] = normalized_query
    return normalized_query


def query_execution_cache_key(*, user_id: int, user_role: str, question: str, scope: str, document_id: str) -> str:
    return build_runtime_cache_key(
        user_id=int(user_id),
        user_role=str(user_role or "").strip().lower(),
        question=" ".join(str(question or "").split()).strip().lower(),
        scope=str(scope or "").strip().lower(),
        document_id=str(document_id or "").strip(),
        version=rag_config.VECTOR_CACHE_VERSION,
        pipeline_cache_version=rag_config.RETRIEVAL_PIPELINE_CACHE_VERSION,
    )


def poll_response_cache_key(*, endpoint: str, user_id: int, user_role: str) -> str:
    return build_runtime_cache_key(
        endpoint=str(endpoint or "").strip().lower(),
        user_id=int(user_id),
        user_role=str(user_role or "").strip().lower(),
    )


def cached_poll_response(*, endpoint: str, user_id: int, user_role: str, builder):
    cache_key = poll_response_cache_key(endpoint=endpoint, user_id=user_id, user_role=user_role)
    cached_response = POLL_RESPONSE_CACHE.get(cache_key)
    if cached_response is not None:
        return cached_response
    response_payload = builder()
    POLL_RESPONSE_CACHE.set(cache_key, response_payload)
    return response_payload


def query_payload_has_meaningful_context(payload) -> bool:
    return any(context_has_meaningful_text(item.get("context") or "") for item in list(payload.get("question_payloads") or []))


def document_source_signature(documents) -> list[dict[str, object]]:
    return [
        {
            "document_id": str((document.metadata or {}).get("document_id") or "").strip(),
            "page": (document.metadata or {}).get("page"),
            "chunk_id": str((document.metadata or {}).get("chunk_id") or (document.metadata or {}).get("section_id") or "").strip(),
            "source_name": str((document.metadata or {}).get("source_name") or (document.metadata or {}).get("source") or "").strip(),
        }
        for document in documents or []
    ]


def _question_context_chunk_signatures(context_text: str) -> set[tuple[str, str]]:
    normalized_context = str(context_text or "").strip()
    if not normalized_context:
        return set()

    signatures = set()
    for match in re.finditer(
        r"Document ID:\s*(?P<document_id>[^\n]+)\n(?:Chunk ID:\s*(?P<chunk_id>[^\n]+)\n)?Content:",
        normalized_context,
        flags=re.IGNORECASE,
    ):
        document_id = str(match.group("document_id") or "").strip()
        raw_chunk_ids = str(match.group("chunk_id") or "").strip()
        resolved_chunk_ids = [chunk_id.strip() for chunk_id in raw_chunk_ids.split(",") if chunk_id.strip()] or [""]
        if document_id:
            for chunk_id in resolved_chunk_ids:
                signatures.add((document_id, chunk_id))
    return signatures


def _question_documents_from_context(context_text: str, documents) -> list:
    signatures = _question_context_chunk_signatures(context_text)
    if not signatures:
        return []

    selected_documents = []
    seen_chunks = set()
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        signature = (
            str(metadata.get("document_id") or "").strip(),
            str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
        )
        if signature not in signatures:
            continue
        chunk_key = _scope_chunk_key(document)
        if chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)
        selected_documents.append(document)
    return selected_documents


def _scope_visibility(metadata: dict) -> str:
    visibility = str(metadata.get("visibility") or "").strip().lower()
    if visibility in {"company", "private"}:
        return visibility

    document_type = str(metadata.get("document_type") or metadata.get("document_scope") or metadata.get("scope") or "").strip().lower()
    if document_type == "policy":
        return "company"
    if document_type == "user_upload":
        return "private"
    return ""


def _scope_owner_id(metadata: dict) -> str:
    return str(
        metadata.get("owner_id")
        or metadata.get("owner_user_id")
        or metadata.get("uploaded_by")
        or metadata.get("user_id")
        or ""
    ).strip()


def _scope_chunk_key(document) -> tuple[str, str, str]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        str(metadata.get("document_id") or "").strip(),
        str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
        " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:160],
    )


def _merge_unique_documents(*document_groups) -> list:
    merged_documents = []
    seen_chunks = set()

    for documents in document_groups:
        for document in documents or []:
            chunk_key = _scope_chunk_key(document)
            if chunk_key in seen_chunks:
                continue
            seen_chunks.add(chunk_key)
            merged_documents.append(document)

    return merged_documents


def enforce_scope_before_generation(documents, *, scope: str, document_id: str, user_id: str, tenant_id: str = "default") -> list:
    normalized_scope = str(scope or "").strip().lower()
    normalized_document_id = str(document_id or "").strip()
    normalized_user_id = str(user_id or "").strip()
    input_documents = list(documents or [])
    filtered_documents = []
    seen_chunks = set()
    document_ids = {
        str((getattr(document, "metadata", {}) or {}).get("document_id") or "").strip()
        for document in input_documents
    }
    document_ids.discard("")
    access_map = get_access_levels(document_ids)

    for document in input_documents:
        metadata = getattr(document, "metadata", {}) or {}
        chunk_document_id = str(metadata.get("document_id") or "").strip()
        access = access_map.get(chunk_document_id)
        if chunk_document_id and not access:
            _safe_log_event(
                "RBAC_METADATA_DRIFT",
                document_id=chunk_document_id,
                drift_fields=["document_missing_in_mysql"],
                scope=normalized_scope,
                tenant_id=tenant_id,
            )
        allowed = document_access_allowed(
            access,
            user_id=normalized_user_id,
            scope=normalized_scope,
            requested_document_id=normalized_document_id,
            tenant_id=tenant_id,
        )

        if access:
            shadowed_by = str(access.get("shadowed_by_supabase_document_id") or "").strip()
            if shadowed_by:
                _safe_log_event(
                    "LOCAL_DOCUMENT_SHADOWED_BY_SUPABASE",
                    document_id=chunk_document_id,
                    canonical_document_id=shadowed_by,
                    scope=normalized_scope,
                    tenant_id=tenant_id,
                )
            qdrant_scope = str(metadata.get("scope") or metadata.get("document_scope") or "").strip().lower()
            qdrant_tenant = str(metadata.get("tenant_id") or "").strip()
            qdrant_bucket = str(metadata.get("bucket_type") or "").strip().lower()
            qdrant_owner = _scope_owner_id(metadata)
            mysql_owner = str(access.get("owner_id") or access.get("owner_user_id") or access.get("uploaded_by") or "").strip()
            drift_fields = []
            if qdrant_tenant and qdrant_tenant != str(access.get("tenant_id") or "").strip():
                drift_fields.append("tenant_id")
            if qdrant_scope and qdrant_scope != str(access.get("scope") or "").strip().lower():
                drift_fields.append("scope")
            if qdrant_bucket and qdrant_bucket != str(access.get("bucket_type") or "").strip().lower():
                drift_fields.append("bucket_type")
            if qdrant_owner and mysql_owner and qdrant_owner != mysql_owner:
                drift_fields.append("ownership")
            if drift_fields:
                _safe_log_event(
                    "RBAC_METADATA_DRIFT",
                    document_id=chunk_document_id,
                    drift_fields=drift_fields,
                    qdrant_tenant=qdrant_tenant,
                    mysql_tenant=access.get("tenant_id"),
                    qdrant_scope=qdrant_scope,
                    mysql_scope=access.get("scope"),
                    qdrant_bucket_type=qdrant_bucket,
                    mysql_bucket_type=access.get("bucket_type"),
                    qdrant_owner=qdrant_owner,
                    mysql_owner=mysql_owner,
                )

        if not allowed:
            continue

        chunk_key = _scope_chunk_key(document)
        if chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)
        filtered_documents.append(document)

    dropped_count = max(0, len(input_documents) - len(filtered_documents))
    drop_reason = "mysql_access_denied" if dropped_count else ""
    if dropped_count:
        request_context = get_request_context()
        logger.warning(
            "RBAC_METADATA_DRIFT | %s",
            json.dumps(
                {
                    "request_id": request_context.get("request_id"),
                    "query_hash": request_context.get("query_hash"),
                    "dropped_count": dropped_count,
                }
            ),
        )

    _safe_log_event(
        "MYSQL_RBAC_POST_RETRIEVAL_GUARD",
        scope=normalized_scope,
        document_id=normalized_document_id,
        user_id=normalized_user_id,
        tenant_id=tenant_id,
        input_count=len(input_documents),
        output_count=len(filtered_documents),
        drop_reason=drop_reason,
    )
    _safe_log_event(
        "RBAC_VALIDATED",
        scope=normalized_scope,
        document_id=normalized_document_id,
        user_id=normalized_user_id,
        tenant_id=tenant_id,
        input_count=len(input_documents),
        output_count=len(filtered_documents),
        drop_reason=drop_reason,
    )
    return filtered_documents


def query_execution_cache_invalidation_reason(question: str, payload, *, current_source_signature: list[dict[str, object]] | None = None) -> str:
    docs = list(payload.get("docs") or [])
    if not docs:
        return "empty_cache"
    if len(docs) < rag_config.MIN_VECTOR_RESULTS_TO_KEEP:
        return "weak_context"
    retrieval_diagnostics = dict(payload.get("retrieval_diagnostics") or {})
    if str(retrieval_diagnostics.get("score_gate_decision") or "blocked") != "passed":
        return "low_score"
    if not query_payload_has_meaningful_context(payload):
        return "no_context"
    if current_source_signature is not None:
        if not current_source_signature:
            return "current_retrieval_empty"
        if list(payload.get("source_signature") or []) != list(current_source_signature):
            return "source_mismatch"
    return ""


def invalidate_response_caches():
    QUERY_EXECUTION_CACHE.clear()
    POLL_RESPONSE_CACHE.clear()


def prepare_question_payloads(question_text: str, docs, *, question_docs_map: dict[str, list] | None = None):
    questions = split_questions(question_text) or [question_text.strip()]
    prepared_payloads = []
    total_context_tokens = 0
    total_source_elapsed_ms = 0.0
    pending_payloads = []

    for item in questions:
        scoped_docs = list((question_docs_map or {}).get(item) or docs or [])
        retrieval_query = _normalized_retrieval_query_once(item)
        request_context = get_request_context()
        normalized_context = {
            key: value
            for key, value in request_context.items()
            if key != "question"
        }
        normalized_context["question"] = retrieval_query

        logger.info(
            "REQUEST_CONTEXT_NORMALIZED | %s",
            json.dumps(
                {
                    "request_id": request_context.get("request_id"),
                    "query_hash": request_context.get("query_hash"),
                    "had_original_question": "question" in request_context,
                    "normalized_question": retrieval_query,
                }
            ),
        )

        def submit_with_request_context(function, *args):
            context = copy_context()
            assert list(normalized_context.keys()).count("question") == 1
            context.run(set_request_context, **normalized_context)
            return rag_config.PREPROCESSING_EXECUTOR.submit(context.run, function, *args)

        pending_payloads.append(
            (
                item,
                retrieval_query,
                scoped_docs,
                submit_with_request_context(compress_context_for_question, retrieval_query, scoped_docs),
            )
        )

    for item, retrieval_query, scoped_docs, compression_future in pending_payloads:
        compression = compression_future.result()
        context_text = compression.get("context") or ""
        preview_text = compression.get("preview") or ""
        estimated_tokens = int(compression.get("estimated_tokens") or 0)
        source_started = time.perf_counter()

        if scoped_docs and not context_has_meaningful_text(context_text):
            context_text = format_context_for_llm(scoped_docs)
            preview_text = normalize_context_text(context_text, limit=rag_config.CONTEXT_PREVIEW_CHARS)
            estimated_tokens = estimate_tokens(context_text)
        context_docs = _question_documents_from_context(context_text, scoped_docs)
        question_docs = list(context_docs or scoped_docs)
        final_context_sources = freeze_final_context_sources(
            question_docs,
            retrieval_channel="final_context",
        )
        source_lines = source_lines_from_sources(final_context_sources)
        total_source_elapsed_ms += round((time.perf_counter() - source_started) * 1000, 2)

        prepared_payloads.append(
            {
                "question": item,
                "context": context_text,
                "preview": preview_text,
                "estimated_tokens": estimated_tokens,
                "source_lines": source_lines,
                "docs": question_docs,
                "final_context_sources": final_context_sources,
                "document_ids": [
                    str((getattr(document, "metadata", {}) or {}).get("document_id") or "").strip()
                    for document in question_docs
                ],
                "chunk_ids": [
                    str((getattr(document, "metadata", {}) or {}).get("chunk_id") or (getattr(document, "metadata", {}) or {}).get("section_id") or "").strip()
                    for document in question_docs
                ],
            }
        )
        total_context_tokens += estimated_tokens

    return prepared_payloads, total_context_tokens, round(total_source_elapsed_ms, 2)


def build_query_execution_payload(*, question: str, current_user: User, user_role: str, scope: str, document_id: str):
    import time

    user_id = str(current_user.id)
    tenant_id = str(getattr(current_user, 'tenant_id', None) or 'default')
    request_context = get_request_context()
    request_id = request_context.get("request_id")
    retrieval_cache = {}

    def retrieve_with_request_cache(retrieval_question: str):
        normalized_retrieval_query = _normalized_retrieval_query_once(retrieval_question)
        query_hash = _query_hash_text(normalized_retrieval_query)
        if query_hash in retrieval_cache:
            logger.info(
                "RETRIEVAL_DUPLICATE_PASS_PREVENTED | %s",
                json.dumps(
                    {
                        "request_id": request_id,
                        "query_hash": query_hash,
                    }
                ),
            )
            cached_docs, cached_diagnostics = retrieval_cache[query_hash]
            return list(cached_docs), dict(cached_diagnostics)

        retrieved_docs, retrieved_diagnostics = retrieve_documents(
            retrieval_question,
            user_role,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tenant_id=tenant_id,
            include_diagnostics=True,
        )
        scoped_docs = enforce_scope_before_generation(
            retrieved_docs,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        if len(scoped_docs) != len(retrieved_docs or []):
            _safe_log_event(
                "scope_validation_filtered_chunks",
                question=retrieval_question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                before=len(retrieved_docs or []),
                after=len(scoped_docs),
            )

        cached_result = (list(scoped_docs or []), dict(retrieved_diagnostics or {}))
        retrieval_cache[query_hash] = cached_result
        return list(cached_result[0]), dict(cached_result[1])

    _safe_log_event(
        "PIPELINE_CHECKPOINT",
        step="before_retrieval",
        question=question[:200],
    )
    retrieval_started = time.perf_counter()
    docs, retrieval_diagnostics = retrieve_with_request_cache(question)
    questions = split_questions(question) or [question.strip()]
    question_docs_map: dict[str, list] = {}
    if len(questions) > 1:
        per_question_documents = []
        per_question_diagnostics = []
        for item in questions:
            item_docs, item_diagnostics = retrieve_with_request_cache(item)
            question_docs_map[item] = list(item_docs or [])
            per_question_documents.append(item_docs)
            per_question_diagnostics.append(
                {
                    "question": item[:200],
                    "retrieved_chunks": len(item_docs or []),
                    "vector_search_called": bool((item_diagnostics or {}).get("vector_search_called")),
                }
            )

        merged_question_docs = _merge_unique_documents(*per_question_documents)
        if merged_question_docs:
            docs = merged_question_docs
        retrieval_diagnostics = dict(retrieval_diagnostics or {})
        retrieval_diagnostics["per_question_retrieval"] = per_question_diagnostics
    _safe_log_event(
        "final_doc_ids_used",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=str(current_user.id),
        document_ids=[
            str((getattr(document, "metadata", {}) or {}).get("document_id") or "").strip()
            for document in docs
        ],
    )
    _safe_log_event(
        "PIPELINE_CHECKPOINT",
        step="after_retrieval",
        question=question[:200],
        retrieved_chunks=len(docs or []),
        vector_search_called=bool((retrieval_diagnostics or {}).get("vector_search_called")),
    )
    cache_identity = {
        "user_id": int(current_user.id),
        "user_role": str(user_role or "").strip().lower(),
        "scope": str(scope or "").strip().lower(),
        "document_id": str(document_id or "").strip(),
    }
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    primary_doc = docs[0] if docs else None
    details = document_details_with_options(primary_doc, db=None, with_highlight=False)
    sources = []
    if not docs:
        _safe_log_event(
            "PIPELINE_CHECKPOINT",
            step="return_retrieval_empty",
            question=question[:200],
            retrieved_chunks=0,
            cacheable=False,
        )

    preprocessing_started = time.perf_counter()
    if docs:
        question_payloads, total_context_tokens, total_source_elapsed_ms = prepare_question_payloads(
            question,
            docs,
            question_docs_map=question_docs_map,
        )
        selected_context = selected_context_payload(docs)
        context_build_elapsed_ms = round((time.perf_counter() - preprocessing_started) * 1000, 2)
        has_meaningful_context = any(context_has_meaningful_text(payload.get("context") or "") for payload in question_payloads)
        sources = merge_context_sources(
            *(payload.get("final_context_sources") or [] for payload in question_payloads),
        )
        if not sources:
            sources = freeze_final_context_sources(docs, retrieval_channel="final_context")
    else:
        question_payloads = []
        total_context_tokens = 0
        total_source_elapsed_ms = 0.0
        selected_context = []
        context_build_elapsed_ms = 0.0
        has_meaningful_context = False
    cacheable = bool(retrieval_diagnostics.get("cacheable")) and len(docs) >= rag_config.MIN_VECTOR_RESULTS_TO_KEEP and has_meaningful_context
    cache_skip_reason = str(retrieval_diagnostics.get("cache_skip_reason") or "")
    if len(docs) < rag_config.MIN_VECTOR_RESULTS_TO_KEEP:
        cache_skip_reason = "weak_context"
    elif not has_meaningful_context or not docs:
        cache_skip_reason = "no_context"
    if not docs:
        cacheable = False

    return {
        "docs": docs,
        "retrieval_called": True,
        "cache_identity": cache_identity,
        "source_signature": document_source_signature(docs),
        "primary_doc": primary_doc,
        "details": details,
        "sources": sources,
        "headers": response_headers(details, sources),
        "question_payloads": question_payloads,
        "selected_context": selected_context,
        "total_context_tokens": total_context_tokens,
        "total_source_elapsed_ms": total_source_elapsed_ms,
        "context_build_elapsed_ms": context_build_elapsed_ms,
        "retrieval_elapsed_ms": retrieval_elapsed_ms,
        "retrieval_diagnostics": retrieval_diagnostics,
        "cacheable": cacheable,
        "cache_skip_reason": cache_skip_reason,
        "cache_hit": False,
    }


def empty_query_execution_payload() -> dict[str, object]:
    details = document_details_with_options(None, db=None, with_highlight=False)
    return {
        "docs": [],
        "retrieval_called": False,
        "cache_identity": {},
        "source_signature": [],
        "primary_doc": None,
        "details": details,
        "sources": [],
        "headers": response_headers(details, []),
        "question_payloads": [],
        "selected_context": [],
        "total_context_tokens": 0,
        "total_source_elapsed_ms": 0.0,
        "context_build_elapsed_ms": 0.0,
        "retrieval_elapsed_ms": 0.0,
        "retrieval_diagnostics": {
            "best_combined_score": 0.0,
            "score_gate_decision": "blocked",
            "cacheable": False,
            "cache_skip_reason": "no_context",
            "score_gate_applied": True,
            "vector_search_called": False,
        },
        "cacheable": False,
        "cache_skip_reason": "no_context",
        "cache_hit": False,
    }


def get_query_execution_payload(*, question: str, current_user: User, user_role: str, scope: str, document_id: str):
    if should_bypass_cache_for_question(question):
        _safe_log_event(
            "query_execution_cache_bypassed",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            reason="interrogative_question",
            question=question[:200],
        )
        return build_query_execution_payload(
            question=question,
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
        )

    cache_key = query_execution_cache_key(
        user_id=current_user.id,
        user_role=user_role,
        question=question,
        scope=scope,
        document_id=document_id,
    )
    cached_payload = QUERY_EXECUTION_CACHE.get(cache_key)
    if cached_payload is not None:
        cached_payload = dict(cached_payload)
        invalidation_reason = ""
        current_source_signature = None
        cache_identity = dict(cached_payload.get("cache_identity") or {})
        if not cache_identity:
            invalidation_reason = "cache_identity_missing"
        else:
            if str(cache_identity.get("user_id")) != str(current_user.id):
                invalidation_reason = "cache_identity_user_mismatch"
            elif str(cache_identity.get("user_role")) != str(user_role or "").strip().lower():
                invalidation_reason = "cache_identity_role_mismatch"
            elif str(cache_identity.get("scope")) != str(scope or "").strip().lower():
                invalidation_reason = "cache_identity_scope_mismatch"
            elif str(cache_identity.get("document_id")) != str(document_id or "").strip():
                invalidation_reason = "cache_identity_document_mismatch"
        if not invalidation_reason:
            invalidation_reason = query_execution_cache_invalidation_reason(
                question,
                cached_payload,
                current_source_signature=current_source_signature,
            )

        retrieval_called = bool(cached_payload.get("retrieval_called"))
        vector_search_called = bool((cached_payload.get("retrieval_diagnostics") or {}).get("vector_search_called"))
        if not retrieval_called or not vector_search_called:
            invalidation_reason = invalidation_reason or "retrieval_not_executed"
            _safe_log_event(
                "CRITICAL_FAILURE",
                reason="retrieval_not_executed",
                retrieval_called=retrieval_called,
                vector_search_called=vector_search_called,
                cache_hit=True,
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=str(current_user.id),
            )

        if not invalidation_reason:
            saved_elapsed_ms = float(cached_payload.get("retrieval_elapsed_ms") or 0.0)
            query_hash = _query_hash_text(question)
            _safe_log_event(
                "RETRIEVAL_CACHE_HIT",
                cache_scope="query_execution",
                query_hash=query_hash,
                saved_elapsed_ms=round(saved_elapsed_ms, 2),
                scope=scope,
                document_id=document_id,
                user_id=str(current_user.id),
            )
            _safe_log_event(
                "RETRIEVAL_REUSED",
                query_hash=query_hash,
                saved_elapsed_ms=round(saved_elapsed_ms, 2),
                scope=scope,
                document_id=document_id,
                user_id=str(current_user.id),
            )
            cached_payload["cache_hit"] = True
            return cached_payload

    payload = build_query_execution_payload(
        question=question,
        current_user=current_user,
        user_role=user_role,
        scope=scope,
        document_id=document_id,
    )
    if payload.get("cacheable"):
        QUERY_EXECUTION_CACHE.set(cache_key, payload)
    payload = dict(payload)
    retrieval_called = bool(payload.get("retrieval_called"))
    vector_search_called = bool((payload.get("retrieval_diagnostics") or {}).get("vector_search_called"))
    if not retrieval_called:
        _safe_log_event(
            "CRITICAL_FAILURE",
            reason="retrieval_not_executed",
            retrieval_called=retrieval_called,
            vector_search_called=vector_search_called,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        raise RuntimeError("CRITICAL: Retrieval never executed")
    if not vector_search_called:
        _safe_log_event(
            "CRITICAL_FAILURE",
            reason="vector_search_not_executed",
            retrieval_called=retrieval_called,
            vector_search_called=vector_search_called,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        raise RuntimeError("Vector search not executed")
    return payload


def get_cached_query_execution_payload(*, question: str, current_user: User, user_role: str, scope: str, document_id: str):
    if should_bypass_cache_for_question(question):
        return None

    cache_key = query_execution_cache_key(
        user_id=current_user.id,
        user_role=user_role,
        question=question,
        scope=scope,
        document_id=document_id,
    )
    cached_payload = QUERY_EXECUTION_CACHE.get(cache_key)
    if cached_payload is None:
        return None
    cached_payload = dict(cached_payload)
    if not list(cached_payload.get("docs") or []):
        return None
    retrieval_called = bool(cached_payload.get("retrieval_called"))
    vector_search_called = bool((cached_payload.get("retrieval_diagnostics") or {}).get("vector_search_called"))
    if not retrieval_called or not vector_search_called:
        return None
    cache_identity = dict(cached_payload.get("cache_identity") or {})
    if not cache_identity:
        return None
    if str(cache_identity.get("user_id")) != str(current_user.id):
        return None
    if str(cache_identity.get("user_role")) != str(user_role or "").strip().lower():
        return None
    if str(cache_identity.get("scope")) != str(scope or "").strip().lower():
        return None
    if str(cache_identity.get("document_id")) != str(document_id or "").strip():
        return None
    return cached_payload
