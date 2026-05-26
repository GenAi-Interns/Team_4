import re
import hashlib
import time
from functools import lru_cache

from backend.rag import config as rag_config
from backend.rag.chunking import get_policy_chunks
from backend.rag.logging_utils import (
    configure_rag_logging,
    get_request_context,
    log_event,
    log_pipeline_trace,
    logger,
    set_request_context,
)
from backend.rag.normalization import normalize_conversation_id, normalize_document_id, normalize_role
from backend.rag.rag_documents import document_details, document_details_with_options, response_headers, sources_payload
from backend.rag.rag_history import save_chat_history
from backend.rag.rag_prompts import get_llm as _service_get_llm, prompt, template
from backend.rag.rag_query_models import Query, query_scope
from backend.rag.rag_cache_version import bump_vector_cache_version
from backend.rag.rag_retrieval_flow import retrieve_documents as _service_retrieve_documents
from backend.rag.vector_store import (
    embedding_model_name,
    get_vector_db,
    persist_vector_db,
    vector_store_indexed_document_ids,
)
from backend.services.document_runtime_cache import get_active_document_ids_cache, get_document_status_map_cache
from backend.services.document_status import TERMINAL_VECTOR_CLEANUP_STATUSES, normalize_document_status
from backend.services.runtime_cache import TTLRuntimeCache, build_runtime_cache_key

VECTOR_COLLECTION_NAME = rag_config.VECTOR_COLLECTION_NAME
RETRIEVAL_EMPTY_MESSAGE = rag_config.RETRIEVAL_EMPTY_MESSAGE
FAST_CONTEXT_CHAR_LIMIT = max(rag_config.CONTEXT_MAX_PROMPT_TOKENS * 4, 12000)
_VECTOR_INTEGRITY_VALIDATED = False
RETRIEVAL_RESULT_CACHE = TTLRuntimeCache(
    ttl_seconds=rag_config.RETRIEVAL_CACHE_TTL_SECONDS,
    max_items=rag_config.QUERY_RESULT_CACHE_MAX_ITEMS,
)


def _normalized_query_scope(scope: str) -> str:
    normalized_scope = str(scope or "all").strip().lower()
    return normalized_scope if normalized_scope in {"all", "company", "my-document", "personal", "hybrid"} else "all"


def invalidate_vector_integrity_cache():
    global _VECTOR_INTEGRITY_VALIDATED
    _VECTOR_INTEGRITY_VALIDATED = False


def _retrieval_cache_key(*, question: str, scope: str, document_id: str, user_id: str, user_role: str) -> str:
    return build_runtime_cache_key(
        question=" ".join(str(question or "").split()).strip().lower(),
        scope=str(scope or "").strip().lower(),
        document_id=str(document_id or "").strip(),
        user_id=str(user_id or "").strip(),
        user_role=str(user_role or "").strip().lower(),
        version=rag_config.VECTOR_CACHE_VERSION,
        pipeline_cache_version=rag_config.RETRIEVAL_PIPELINE_CACHE_VERSION,
    )


def _query_hash_text(value: str) -> str:
    normalized = " ".join(str(value or "").split()).strip().lower()
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _request_retrieval_cache_key(
    *,
    query_hash: str,
    scope: str,
    document_id: str,
    user_id: str,
    user_role: str,
    tenant_id: str,
) -> str:
    return build_runtime_cache_key(
        query_hash=str(query_hash or "").strip(),
        scope=str(scope or "").strip().lower(),
        document_id=str(document_id or "").strip(),
        user_id=str(user_id or "").strip(),
        user_role=str(user_role or "").strip().lower(),
        tenant_id=str(tenant_id or "default").strip() or "default",
        version=rag_config.VECTOR_CACHE_VERSION,
        pipeline_cache_version=rag_config.RETRIEVAL_PIPELINE_CACHE_VERSION,
    )


def _request_retrieval_cache() -> dict:
    request_context = get_request_context()
    cache = request_context.get("retrieval_results_by_query_hash")
    if not isinstance(cache, dict):
        cache = {}
        set_request_context(retrieval_results_by_query_hash=cache)
    return cache


def _retrieval_cache_payload(documents, diagnostics, *, query_hash: str, elapsed_ms: float) -> dict[str, object]:
    normalized_diagnostics = dict(diagnostics or {})
    normalized_diagnostics.setdefault("retrieval_elapsed_ms", elapsed_ms)
    normalized_diagnostics.setdefault("query_hash", query_hash)
    return {
        "documents": list(documents or []),
        "diagnostics": normalized_diagnostics,
        "query_hash": query_hash,
        "elapsed_ms": elapsed_ms,
    }


def _cached_retrieval_result(payload):
    cached_documents = list((payload or {}).get("documents") or [])
    cached_diagnostics = _retrieval_diagnostics_for_documents(
        cached_documents,
        (payload or {}).get("diagnostics"),
    )
    return cached_documents, cached_diagnostics


def _default_retrieval_diagnostics():
    return {
        "best_combined_score": 0.0,
        "score_gate_decision": "blocked",
        "cacheable": False,
        "cache_skip_reason": "no_context",
        "score_gate_applied": True,
        "vector_search_called": False,
    }


def _retrieval_diagnostics_for_documents(documents, diagnostics=None):
    if diagnostics:
        normalized = dict(diagnostics)
        normalized.setdefault("best_combined_score", 0.0)
        normalized.setdefault("score_gate_decision", "blocked")
        normalized.setdefault("cacheable", False)
        normalized.setdefault("cache_skip_reason", "no_context")
        normalized.setdefault("score_gate_applied", True)
        normalized.setdefault("vector_search_called", False)
        return normalized

    if not documents:
        return _default_retrieval_diagnostics()

    return {
        "best_combined_score": 0.0,
        "score_gate_decision": "blocked",
        "cacheable": False,
        "cache_skip_reason": "low_score",
        "score_gate_applied": True,
        "vector_search_called": False,
    }


def retrieve_documents(
    question: str,
    user_role: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
    *,
    include_diagnostics: bool = False,
    tenant_id: str = "default",
):
    normalized_user_role = normalize_role(user_role)
    requested_scope = _normalized_query_scope(scope)
    requested_document_id = normalize_document_id(document_id)
    requested_user_id = normalize_document_id(user_id)
    normalized_tenant_id = str(tenant_id or "default").strip() or "default"
    query_hash = _query_hash_text(question)
    log_event(
        "RETRIEVAL_ENTRY",
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
    )
    log_pipeline_trace(
        stage="retrieval_entry",
        input_count=1,
        output_count=1,
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
    )
    cache_key = _retrieval_cache_key(
        question=question,
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
        user_role=normalized_user_role,
    )
    request_cache_key = _request_retrieval_cache_key(
        query_hash=query_hash,
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
        user_role=normalized_user_role,
        tenant_id=normalized_tenant_id,
    )
    request_cache = _request_retrieval_cache()
    request_cached_payload = request_cache.get(request_cache_key)
    if isinstance(request_cached_payload, dict):
        cached_documents, cached_diagnostics = _cached_retrieval_result(request_cached_payload)
        saved_elapsed_ms = float(
            cached_diagnostics.get("retrieval_elapsed_ms")
            or request_cached_payload.get("elapsed_ms")
            or 0.0
        )
        log_event(
            "RETRIEVAL_CACHE_HIT",
            cache_scope="request",
            query_hash=query_hash,
            saved_elapsed_ms=round(saved_elapsed_ms, 2),
            scope=requested_scope,
            document_id=requested_document_id,
            user_id=requested_user_id,
        )
        log_event(
            "RETRIEVAL_REUSED",
            query_hash=query_hash,
            saved_elapsed_ms=round(saved_elapsed_ms, 2),
            scope=requested_scope,
            document_id=requested_document_id,
            user_id=requested_user_id,
        )
        log_event(
            "RETRIEVAL_DUPLICATE_PASS_PREVENTED",
            query_hash=query_hash,
            saved_elapsed_ms=round(saved_elapsed_ms, 2),
            scope=requested_scope,
            document_id=requested_document_id,
            user_id=requested_user_id,
        )
        if include_diagnostics:
            return cached_documents, cached_diagnostics
        return cached_documents

    cached_payload = RETRIEVAL_RESULT_CACHE.get(cache_key)
    if isinstance(cached_payload, dict):
        cached_documents, cached_diagnostics = _cached_retrieval_result(cached_payload)
        request_cache[request_cache_key] = cached_payload
        saved_elapsed_ms = float(cached_diagnostics.get("retrieval_elapsed_ms") or cached_payload.get("elapsed_ms") or 0.0)
        log_event(
            "RETRIEVAL_CACHE_HIT",
            cache_scope="local_memory",
            query_hash=query_hash,
            saved_elapsed_ms=round(saved_elapsed_ms, 2),
            scope=requested_scope,
            document_id=requested_document_id,
            user_id=requested_user_id,
        )
        log_event(
            "RETRIEVAL_REUSED",
            query_hash=query_hash,
            saved_elapsed_ms=round(saved_elapsed_ms, 2),
            scope=requested_scope,
            document_id=requested_document_id,
            user_id=requested_user_id,
        )
        if include_diagnostics:
            return cached_documents, cached_diagnostics
        return cached_documents

    log_event(
        "RETRIEVAL_CACHE_MISS",
        query_hash=query_hash,
        saved_elapsed_ms=0,
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
    )
    retrieval_started = time.perf_counter()
    documents, service_diagnostics = _service_retrieve_documents(
        question,
        normalized_user_role,
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
        include_diagnostics=True,
        tenant_id=normalized_tenant_id,
    )
    documents = list(documents)
    diagnostics = _retrieval_diagnostics_for_documents(documents, service_diagnostics)
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    diagnostics["retrieval_elapsed_ms"] = float(diagnostics.get("retrieval_elapsed_ms") or retrieval_elapsed_ms)
    diagnostics["query_hash"] = query_hash
    cache_payload = _retrieval_cache_payload(
        documents,
        diagnostics,
        query_hash=query_hash,
        elapsed_ms=float(diagnostics["retrieval_elapsed_ms"]),
    )
    request_cache[request_cache_key] = cache_payload
    if diagnostics["score_gate_decision"] == "passed":
        RETRIEVAL_RESULT_CACHE.set(cache_key, cache_payload)
    if include_diagnostics:
        return documents, diagnostics
    return documents


def _normalized_prompt_question(question: str) -> str:
    questions = [line.strip() for line in str(question or "").splitlines() if line.strip()]
    if not questions:
        return ""
    if len(questions) == 1:
        return questions[0]
    return "\n".join(f"{index}. {item}" for index, item in enumerate(questions, start=1))


def _prompt_context_has_text(context: str) -> bool:
    normalized_context = str(context or "").strip()
    if not normalized_context:
        return False

    without_headers = re.sub(r"\[[^\]]+\]", " ", normalized_context)
    without_labels = re.sub(r"Document ID:\s*\S+", " ", without_headers, flags=re.IGNORECASE)
    substantive_terms = [
        token
        for token in re.findall(r"[a-z0-9]+", without_labels.lower())
        if token not in {"page", "pages", "document", "id", "source", "content", "unknown"}
    ]
    return len(substantive_terms) >= 3


def _limit_context_for_prompt(context: str, *, limit: int = FAST_CONTEXT_CHAR_LIMIT) -> str:
    normalized_context = str(context or "").strip()
    if len(normalized_context) <= limit:
        return normalized_context

    selected_blocks = []
    used_chars = 0
    for block in re.split(r"\n{2,}", normalized_context):
        clean_block = block.strip()
        if not clean_block:
            continue
        next_length = used_chars + len(clean_block) + (2 if selected_blocks else 0)
        if selected_blocks and next_length > limit:
            break
        if not selected_blocks and len(clean_block) > limit:
            selected_sentences = []
            sentence_chars = 0
            for sentence in re.split(r"(?<=[.!?])\s+", clean_block):
                clean_sentence = sentence.strip()
                if not clean_sentence:
                    continue
                next_sentence_length = sentence_chars + len(clean_sentence) + (1 if selected_sentences else 0)
                if selected_sentences and next_sentence_length > limit:
                    break
                if not selected_sentences and len(clean_sentence) > limit:
                    return clean_sentence
                selected_sentences.append(clean_sentence)
                sentence_chars = next_sentence_length
            return " ".join(selected_sentences).strip()
        selected_blocks.append(clean_block)
        used_chars = next_length

    return "\n\n".join(selected_blocks).strip()


def format_answer_prompt(context: str, question: str) -> str:
    started = time.perf_counter()
    normalized_context = _limit_context_for_prompt(context)
    normalized_question = _normalized_prompt_question(question)
    if not normalized_context:
        log_event("query_prompt_skipped", question=normalized_question[:200], context_length=len(normalized_context), reason="empty-context")
        return ""
    if not _prompt_context_has_text(normalized_context):
        log_event("query_prompt_low_signal_context", question=normalized_question[:200], context_length=len(normalized_context))
    prompt_text = template.format(context=normalized_context, question=normalized_question)
    log_event(
        "CONTEXT_TIME",
        question=normalized_question[:200],
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        context_length=len(normalized_context),
        prompt_length=len(prompt_text),
    )
    return prompt_text


class _TimedLLMProxy:
    def __init__(self, llm):
        self._llm = llm

    def stream(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            for chunk in self._llm.stream(*args, **kwargs):
                yield chunk
        finally:
            log_event("LLM_TIME", mode="stream", elapsed_ms=round((time.perf_counter() - started) * 1000, 2))

    def invoke(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self._llm.invoke(*args, **kwargs)
        finally:
            log_event("LLM_TIME", mode="invoke", elapsed_ms=round((time.perf_counter() - started) * 1000, 2))

    def __getattr__(self, name):
        return getattr(self._llm, name)


@lru_cache(maxsize=1)
def get_llm():
    return _TimedLLMProxy(_service_get_llm())


def _validate_vector_integrity(*, cleanup_terminal_statuses: bool = False):
    global _VECTOR_INTEGRITY_VALIDATED
    active_document_ids = {normalize_document_id(document_id) for document_id in get_active_document_ids_cache() if normalize_document_id(document_id)}
    if _VECTOR_INTEGRITY_VALIDATED and not cleanup_terminal_statuses:
        return active_document_ids

    if not cleanup_terminal_statuses:
        _VECTOR_INTEGRITY_VALIDATED = True
        return active_document_ids

    status_snapshot = {
        normalize_document_id(document_id): normalize_document_status(status)
        for document_id, status in get_document_status_map_cache().items()
        if normalize_document_id(document_id)
    }
    stale_document_ids = {
        document_id
        for document_id in vector_store_indexed_document_ids()
        if document_id not in active_document_ids
        or status_snapshot.get(document_id) in TERMINAL_VECTOR_CLEANUP_STATUSES
    }
    if stale_document_ids:
        from backend.core.document_indexing import delete_document_vectors

        for document_id in sorted(stale_document_ids):
            try:
                delete_document_vectors(document_id)
            except Exception:
                logger.warning("Could not remove stale vectors for document %s", document_id, exc_info=True)
        invalidate_vector_integrity_cache()
    _VECTOR_INTEGRITY_VALIDATED = True
    return active_document_ids


__all__ = [name for name in globals() if not name.startswith("_")]
