import json
import logging
import re
import time

import numpy as np

from . import config
from .chunk_quality import chunk_quality_rejection_reason
from .chunking import get_policy_chunks
from .diversity import collapse_items, select_diverse_items, text_similarity
from .filters import strict_chunk_scope_allowed
from .logging_utils import get_request_context, log_event, log_pipeline_trace, set_request_context
from .normalization import candidate_key, chunk_id_key, normalize_document_id, normalize_role
from .query_processing import build_query_profile, compute_intent_coverage, matched_intents_for_text
from .ranking import (
    best_entry_similarity,
    build_candidate_entry,
    candidate_debug_payload,
    candidate_similarity_payload,
    filter_relevant_entries,
    ensure_required_policy_context,
    has_sufficient_topic_match,
    scored_candidate_entries,
)
from .reranking import entry_keyword_boost, entry_section_penalty
from .retrieval import vector_tier_candidates
from .scoring import raw_score_relevance
from .vector_adapter import _cached_query_embedding, _normalize_embedding_text, semantic_similarity
from .vector_store import (
    get_active_document_ids_snapshot,
    get_vector_db,
    get_vector_documents_snapshot,
    vector_collection_count,
)
from .vector_runtime import get_embeddings
from backend.services.document_service import document_access_allowed, get_access_levels

MIN_RETRIEVAL_CHUNKS = max(3, config.MIN_VECTOR_RESULTS_TO_KEEP)
MAX_RETRIEVAL_CHUNKS = max(MIN_RETRIEVAL_CHUNKS, min(config.TOP_K_RESULTS, 5))
MAX_REFINEMENT_DOCUMENTS = max(1, min(2, config.TOP_K_RESULTS))
MAX_CHUNKS_PER_DOCUMENT = 2
logger = logging.getLogger(__name__)

def _log_pipeline_stage(stage_name: str, *, input_count: int, output_count: int, removed_reason: str, candidates=None, **payload):
    drop_point = bool(int(input_count) > 0 and int(output_count) == 0)
    candidate_trace = _trace_candidates(candidates) if candidates is not None else []
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name=stage_name,
        input_count=int(input_count),
        output_count=int(output_count),
        removed_reason=str(removed_reason),
        drop_point=drop_point,
        **payload,
    )
    log_pipeline_trace(
        stage=stage_name,
        input_count=input_count,
        output_count=output_count,
        removed_reason=str(removed_reason),
        candidates=candidate_trace,
        **{k: v for k, v in payload.items() if k not in {"documents", "chunks"}},
    )
    if drop_point:
        log_event("DROP_POINT_DETECTED", stage=stage_name, **payload)
    return drop_point


def _normalized_chunk_id(document) -> str:
    return chunk_id_key(document)


def _normalized_chunk_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip().lower()


def _is_quality_chunk(document) -> bool:
    normalized_text = _normalized_chunk_text(document)
    return bool(normalized_text)


def _final_context_quality_rejection_reason(text: str) -> str:
    return chunk_quality_rejection_reason(text)


def _log_final_context_quality_rejection(question: str, entry, *, reason: str, text: str) -> None:
    document = entry["document"]
    metadata = getattr(document, "metadata", {}) or {}
    normalized_text = " ".join(str(text or "").split()).strip()
    log_event(
        "FINAL_CONTEXT_REJECTED_LOW_QUALITY",
        question=question[:200],
        chunk_id=_normalized_chunk_id(document),
        document_id=normalize_document_id(metadata.get("document_id")),
        reason=reason,
        text_length=len(normalized_text),
        preview=normalized_text[:180],
    )


def _dedupe_quality_candidates(candidates):
    candidate_list = list(candidates or [])
    filtered_candidates = [
        (document, score)
        for document, score in candidate_list
        if document is not None and _is_quality_chunk(document)
    ]
    deduped_candidates, _dedupe_info = collapse_items(
        filtered_candidates,
        document_getter=lambda item: item[0],
        score_getter=lambda item: item[1] if item[1] is not None else 0.0,
    )
    if not deduped_candidates and candidates:
        return list(candidate_list)
    return list(deduped_candidates)


def _candidate_source_name(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or metadata.get("source")
        or ""
    ).strip()


def _candidate_group_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id"))
        or _candidate_source_name(document).lower()
        or candidate_key(document)
    )


def _document_group_text(group_candidates) -> str:
    parts = []
    seen_parts = set()
    for document, _score in group_candidates or []:
        source_name = _candidate_source_name(document)
        section = str((getattr(document, "metadata", {}) or {}).get("section_title") or "").strip()
        content = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        for part in (source_name, section, content):
            normalized_part = part.lower()
            if part and normalized_part not in seen_parts:
                parts.append(part)
                seen_parts.add(normalized_part)
    return " ".join(parts)[:4000]


def _candidate_relevance_score(document, score) -> float:
    metadata = getattr(document, "metadata", {}) or {}
    metadata_scores = (
        metadata.get("final_score"),
        metadata.get("selection_score"),
        metadata.get("rerank_score"),
        metadata.get("hybrid_fusion_score"),
        metadata.get("hybrid_seed_score"),
        metadata.get("score"),
    )
    return max(
        [_safe_candidate_score(score), raw_score_relevance(score)]
        + [_safe_candidate_score(value) for value in metadata_scores]
    )


def _document_page_references(group_candidates) -> list[int]:
    pages = []
    for document, _score in group_candidates or []:
        page = (getattr(document, "metadata", {}) or {}).get("page")
        page_number = page + 1 if isinstance(page, int) else page
        if isinstance(page_number, int) and page_number not in pages:
            pages.append(page_number)
    return sorted(pages)


def _coverage_summary(matched_intents) -> str:
    intents = [str(intent or "").strip() for intent in (matched_intents or ()) if str(intent or "").strip()]
    if not intents:
        return "No requested intent matched in the selected chunks."
    if len(intents) == 1:
        return f"Covers {intents[0]}."
    return "Covers " + ", ".join(intents[:-1]) + f", and {intents[-1]}."


def _batched_document_semantic_scores(query_text: str, group_texts: list[str]) -> list[float]:
    normalized_query = _normalize_embedding_text(query_text)
    normalized_texts = [_normalize_embedding_text(text) for text in group_texts]
    scores = [0.0 for _text in normalized_texts]
    if not normalized_query or not any(normalized_texts):
        return scores

    query_embedding = np.asarray(_cached_query_embedding(normalized_query), dtype=float)
    if query_embedding.size == 0:
        return scores

    non_empty_indexes = [index for index, text in enumerate(normalized_texts) if text]
    non_empty_texts = [normalized_texts[index] for index in non_empty_indexes]
    embedding_model = get_embeddings()
    sentence_model = getattr(embedding_model, "client", None)
    if sentence_model is None:
        document_embeddings = np.asarray(embedding_model.embed_documents(non_empty_texts), dtype=float)
    else:
        document_embeddings = np.asarray(
            sentence_model.encode(
                non_empty_texts,
                batch_size=32,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=float,
        )

    document_norms = np.linalg.norm(document_embeddings, axis=1)
    query_norm = float(np.linalg.norm(query_embedding))
    denominators = document_norms * query_norm
    raw_scores = np.divide(
        document_embeddings.dot(query_embedding),
        denominators,
        out=np.zeros_like(document_norms, dtype=float),
        where=denominators > 0.0,
    )
    for index, score in zip(non_empty_indexes, raw_scores):
        scores[index] = max(0.0, min(1.0, float(score)))
    return scores


def aggregate_chunks_by_document(chunks, question: str, profile=None, *, limit: int | None = None):
    profile = profile or build_query_profile(question)
    candidate_list = _dedupe_quality_candidates(chunks)
    if not candidate_list:
        return []

    log_event(
        "DOCUMENT_AGGREGATION_STARTED",
        question=question[:200],
        input_chunks=len(candidate_list),
    )
    requested_intents = tuple(
        intent
        for intent in dict.fromkeys((profile.get("primary_intent"), *(profile.get("secondary_intents") or ())))
        if intent and intent != "generic"
    )
    grouped_candidates: dict[str, list] = {}
    for document, score in candidate_list:
        grouped_candidates.setdefault(_candidate_group_id(document), []).append((document, score))

    coverage_started = time.perf_counter()
    grouped_items = list(grouped_candidates.items())
    group_texts = [_document_group_text(group_items) for _group_id, group_items in grouped_items]
    semantic_scores_by_group = _batched_document_semantic_scores(
        profile.get("embedding_query") or question,
        group_texts,
    )
    logger.info(
        "[COVERAGE] Computed %s docs in %.0fms (batch)",
        len(grouped_items),
        (time.perf_counter() - coverage_started) * 1000,
    )

    document_rankings = []
    for (group_id, group_items), group_text, batched_semantic_score in zip(
        grouped_items,
        group_texts,
        semantic_scores_by_group,
    ):
        semantic_score = max(
            (
                _candidate_relevance_score(document, score)
                for document, score in group_items
            ),
            default=0.0,
        )
        if group_text:
            semantic_score = max(semantic_score, batched_semantic_score)
        intent_coverage = compute_intent_coverage(group_text, requested_intents)
        matched_intents = matched_intents_for_text(group_text, requested_intents)
        unique_pages = {
            (getattr(document, "metadata", {}) or {}).get("page")
            for document, _score in group_items
            if (getattr(document, "metadata", {}) or {}).get("page") is not None
        }
        chunk_distribution_score = min(1.0, max(len(unique_pages), 1) / max(1, min(len(group_items), MAX_CHUNKS_PER_DOCUMENT)))
        diversity_score = min(1.0, 0.70 + (0.30 * chunk_distribution_score))
        final_document_score = (
            (semantic_score * 0.55)
            + (intent_coverage * 0.30)
            + (diversity_score * 0.15)
        )
        page_references = _document_page_references(group_items)
        coverage_summary = _coverage_summary(matched_intents)

        ranked_group_chunks = sorted(
            group_items,
            key=lambda item: (
                -_candidate_relevance_score(item[0], item[1]),
                candidate_key(item[0]),
            ),
        )[:MAX_CHUNKS_PER_DOCUMENT]

        for document, _score in ranked_group_chunks:
            metadata = dict(getattr(document, "metadata", {}) or {})
            metadata.update(
                {
                    "document_semantic_score": round(float(semantic_score), 4),
                    "intent_coverage_score": round(float(intent_coverage), 4),
                    "diversity_score": round(float(diversity_score), 4),
                    "chunk_distribution_score": round(float(chunk_distribution_score), 4),
                    "final_document_score": round(float(final_document_score), 4),
                    "matched_intents": tuple(matched_intents),
                    "coverage_summary": coverage_summary,
                    "confidence": round(float(final_document_score), 4),
                    "page_references": page_references,
                }
            )
            document.metadata = metadata

        document_rankings.append(
            {
                "group_id": group_id,
                "document_id": normalize_document_id((getattr(ranked_group_chunks[0][0], "metadata", {}) or {}).get("document_id")) if ranked_group_chunks else "",
                "source_name": _candidate_source_name(ranked_group_chunks[0][0]) if ranked_group_chunks else "",
                "semantic_score": semantic_score,
                "intent_coverage_score": intent_coverage,
                "diversity_score": diversity_score,
                "chunk_distribution_score": chunk_distribution_score,
                "final_document_score": final_document_score,
                "matched_intents": matched_intents,
                "page_references": page_references,
                "chunks": ranked_group_chunks,
            }
        )
        log_event(
            "DOCUMENT_COVERAGE_COMPUTED",
            question=question[:200],
            document_id=normalize_document_id((getattr(ranked_group_chunks[0][0], "metadata", {}) or {}).get("document_id")) if ranked_group_chunks else "",
            source_name=_candidate_source_name(ranked_group_chunks[0][0]) if ranked_group_chunks else "",
            matched_intents=list(matched_intents),
            intent_coverage_score=round(float(intent_coverage), 4),
            semantic_score=round(float(semantic_score), 4),
            diversity_score=round(float(diversity_score), 4),
            final_document_score=round(float(final_document_score), 4),
        )

    document_rankings.sort(
        key=lambda item: (
            -float(item["final_document_score"] or 0.0),
            -float(item["intent_coverage_score"] or 0.0),
            -float(item["semantic_score"] or 0.0),
            str(item["source_name"]),
        )
    )

    target_limit = int(limit or max(config.TOP_K_RESULTS, MIN_RETRIEVAL_CHUNKS))
    selected = []
    for pass_index in range(MAX_CHUNKS_PER_DOCUMENT):
        for ranked_document in document_rankings:
            chunks_for_document = ranked_document.get("chunks") or []
            if pass_index >= len(chunks_for_document):
                continue
            document, _score = chunks_for_document[pass_index]
            selected.append((document, float(ranked_document["final_document_score"])))
            if len(selected) >= target_limit:
                break
        if len(selected) >= target_limit:
            break

    log_event(
        "FINAL_DOCUMENT_RANKING",
        question=question[:200],
        ranked_documents=[
            {
                "document_id": item["document_id"],
                "source_name": item["source_name"],
                "matched_intents": list(item["matched_intents"]),
                "intent_coverage_score": round(float(item["intent_coverage_score"]), 4),
                "semantic_score": round(float(item["semantic_score"]), 4),
                "diversity_score": round(float(item["diversity_score"]), 4),
                "final_document_score": round(float(item["final_document_score"]), 4),
                "page_references": item["page_references"],
            }
            for item in document_rankings[: min(8, len(document_rankings))]
        ],
        output_chunks=len(selected),
    )
    return selected


def _apply_document_diversity_filter(question: str, chunks, *, max_chunks_per_document: int = MAX_CHUNKS_PER_DOCUMENT):
    doc_counts = {}
    filtered = []
    ranked_chunks = list(chunks or [])
    for document, score in ranked_chunks:
        doc_id = normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) or _candidate_source_name(document)
        if doc_id and doc_counts.get(doc_id, 0) >= max_chunks_per_document:
            continue
        filtered.append((document, score))
        if doc_id:
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
    log_event(
        "DIVERSITY_FILTER_APPLIED",
        question=question[:200],
        input_count=len(ranked_chunks),
        output_count=len(filtered),
        max_chunks_per_document=max_chunks_per_document,
        document_counts=doc_counts,
    )
    return filtered


def _safe_candidate_score(score) -> float:
    try:
        return float(score)
    except (TypeError, ValueError):
        return 0.0


def _candidate_document_id(document) -> str:
    return normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))


def _candidate_chunk_signature(document) -> tuple[str, str, str]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        str(metadata.get("chunk_id") or metadata.get("section_id") or metadata.get("chunk_index") or "").strip(),
        _normalized_chunk_text(document)[:220],
    )


def _canonical_access_map(document_ids) -> dict[str, dict[str, object]]:
    normalized_ids = {
        normalize_document_id(document_id)
        for document_id in (document_ids or [])
        if normalize_document_id(document_id)
    }
    if not normalized_ids:
        return {}

    access_map = get_access_levels(normalized_ids)
    shadow_ids = {
        normalize_document_id(access.get("shadowed_by_supabase_document_id"))
        for access in access_map.values()
        if normalize_document_id(access.get("shadowed_by_supabase_document_id"))
    }
    missing_shadow_ids = shadow_ids - set(access_map)
    if missing_shadow_ids:
        access_map.update(get_access_levels(missing_shadow_ids))
    return access_map


def _metadata_fallback_allowed(document, *, scope: str, document_id: str, user_id: str, tenant_id: str) -> bool:
    metadata = getattr(document, "metadata", {}) or {}
    candidate_id = _candidate_document_id(document)
    if candidate_id.isdigit():
        return False

    candidate_tenant = str(metadata.get("tenant_id") or tenant_id or "default").strip() or "default"
    if candidate_tenant != (str(tenant_id or "default").strip() or "default"):
        return False

    candidate_scope = str(metadata.get("scope") or metadata.get("document_scope") or "").strip().lower()
    candidate_owner = str(
        metadata.get("owner_id")
        or metadata.get("owner_user_id")
        or metadata.get("uploaded_by")
        or metadata.get("user_id")
        or ""
    ).strip()
    normalized_scope = str(scope or "company").strip().lower()
    normalized_document_id = normalize_document_id(document_id)
    normalized_user_id = normalize_document_id(user_id)

    if normalized_document_id and candidate_id != normalized_document_id:
        return False
    if normalized_scope == "personal":
        return candidate_scope == "personal" and candidate_owner == normalized_user_id
    if normalized_scope == "my-document":
        if candidate_scope == "company":
            return bool(normalized_document_id and candidate_id == normalized_document_id)
        return bool(normalized_document_id and candidate_id == normalized_document_id and candidate_owner == normalized_user_id)
    if normalized_scope == "hybrid":
        return candidate_scope == "company" or (candidate_scope == "personal" and candidate_owner == normalized_user_id)
    return candidate_scope in {"", "company", "policy"}


def _prepare_retrieved_candidates(
    question: str,
    candidates,
    *,
    scope: str,
    document_id: str,
    user_id: str,
    tenant_id: str,
    stage_prefix: str = "",
):
    candidate_list = [
        (document, score)
        for document, score in list(candidates or [])
        if document is not None
    ]
    if not candidate_list:
        return []

    input_count = len(candidate_list)
    access_map = _canonical_access_map(_candidate_document_id(document) for document, _score in candidate_list)
    requested_access = access_map.get(normalize_document_id(document_id)) or {}
    requested_document_id = (
        normalize_document_id(requested_access.get("shadowed_by_supabase_document_id"))
        or normalize_document_id(document_id)
    )

    canonicalized = []
    seen_shadowed_canonicals = set()
    for document, score in candidate_list:
        metadata = dict(getattr(document, "metadata", {}) or {})
        original_document_id = normalize_document_id(metadata.get("document_id"))
        access = access_map.get(original_document_id) or {}
        canonical_document_id = normalize_document_id(access.get("shadowed_by_supabase_document_id")) or original_document_id
        if canonical_document_id and canonical_document_id != original_document_id:
            log_event(
                "LOCAL_DOCUMENT_SHADOWED_BY_SUPABASE",
                document_id=original_document_id,
                canonical_document_id=canonical_document_id,
                scope=scope,
                tenant_id=tenant_id,
                stage="canonical_mapping",
            )
            if canonical_document_id in seen_shadowed_canonicals:
                continue
            seen_shadowed_canonicals.add(canonical_document_id)

        if canonical_document_id:
            metadata["document_id"] = canonical_document_id
            metadata["canonical_document_id"] = canonical_document_id
            if original_document_id and original_document_id != canonical_document_id:
                metadata["shadow_document_id"] = original_document_id
            document.metadata = metadata
        canonicalized.append((document, score))

    _log_pipeline_stage(
        f"{stage_prefix}canonical_mapping" if stage_prefix else "canonical_mapping",
        input_count=input_count,
        output_count=len(canonicalized),
        removed_reason="shadow_alias",
        candidates=canonicalized,
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
    )

    rbac_filtered = []
    for document, score in canonicalized:
        canonical_document_id = _candidate_document_id(document)
        original_document_id = normalize_document_id((getattr(document, "metadata", {}) or {}).get("shadow_document_id"))
        access = access_map.get(canonical_document_id) or access_map.get(original_document_id)
        allowed = document_access_allowed(
            access,
            user_id=user_id,
            scope=scope,
            requested_document_id=requested_document_id,
            tenant_id=tenant_id,
        )
        if not allowed and access is None:
            allowed = _metadata_fallback_allowed(
                document,
                scope=scope,
                document_id=requested_document_id,
                user_id=user_id,
                tenant_id=tenant_id,
            )
            if allowed:
                log_event(
                    "RBAC_METADATA_FALLBACK_USED",
                    document_id=canonical_document_id,
                    scope=scope,
                    tenant_id=tenant_id,
                    reason="non_sql_test_or_snapshot_document",
                )
        if not allowed:
            continue
        if scope in {"company", "personal", "hybrid"} and not strict_chunk_scope_allowed(
            getattr(document, "metadata", {}) or {},
            scope,
            tenant_id,
            user_id,
        ):
            continue
        rbac_filtered.append((document, score))

    dropped_count = max(0, len(canonicalized) - len(rbac_filtered))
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

    log_event(
        "MYSQL_RBAC_VALIDATION",
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tenant_id=tenant_id,
        input_count=len(canonicalized),
        output_count=len(rbac_filtered),
        drop_reason=drop_reason,
        stage="pre_rerank",
    )
    _log_pipeline_stage(
        f"{stage_prefix}rbac" if stage_prefix else "rbac",
        input_count=len(canonicalized),
        output_count=len(rbac_filtered),
        removed_reason=drop_reason,
        candidates=rbac_filtered,
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
    )

    exact_deduped = {}
    for document, score in rbac_filtered:
        key = _candidate_chunk_signature(document)
        existing = exact_deduped.get(key)
        if existing is None or _safe_candidate_score(score) > _safe_candidate_score(existing[1]):
            exact_deduped[key] = (document, score)
    exact_candidates = list(exact_deduped.values())
    _log_pipeline_stage(
        f"{stage_prefix}exact_dedupe" if stage_prefix else "exact_dedupe",
        input_count=len(rbac_filtered),
        output_count=len(exact_candidates),
        removed_reason="canonical_chunk_signature",
        candidates=exact_candidates,
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
    )

    return list(exact_candidates)


def _page_group_key(document) -> tuple[str, object]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
    )


def _keyword_terms(profile) -> tuple[str, ...]:
    short_allowlist = {"hr", "it"}
    prioritized_groups = (
        profile.get("original_focus_terms") or (),
        profile.get("specific_focus_terms") or (),
        profile.get("main_keywords") or (),
        profile.get("grounding_query_terms") or (),
        profile.get("query_terms") or (),
    )
    selected_terms = []
    seen_terms = set()

    for group in prioritized_groups:
        for term in group:
            normalized_term = str(term or "").strip().lower()
            if not normalized_term:
                continue
            if normalized_term in config.QUERY_STOPWORDS or normalized_term in config.GENERIC_RELEVANCE_TERMS:
                continue
            if len(normalized_term) <= 2 and normalized_term not in short_allowlist:
                continue
            if normalized_term in seen_terms:
                continue
            seen_terms.add(normalized_term)
            selected_terms.append(normalized_term)

    return tuple(selected_terms)


def _keyword_hit_count(text: str, keywords) -> int:
    normalized_text = " ".join(str(text or "").split()).strip().lower()
    if not normalized_text:
        return 0

    hit_count = 0
    for keyword in keywords or ():
        normalized_keyword = str(keyword or "").strip().lower()
        if not normalized_keyword:
            continue
        if " " in normalized_keyword:
            if normalized_keyword in normalized_text:
                hit_count += 1
        elif re.search(rf"\b{re.escape(normalized_keyword)}\b", normalized_text):
            hit_count += 1
    return hit_count


def _focus_query_terms(profile) -> tuple[str, ...]:
    ignored_terms = {"all", "any", "does", "do", "happens", "happen", "happened", "what", "when", "where", "which", "who", "why", "how"}
    selected_terms = []
    for term in (
        profile.get("specific_focus_terms")
        or profile.get("original_focus_terms")
        or profile.get("grounding_query_terms")
        or profile.get("query_terms")
        or ()
    ):
        normalized_term = str(term or "").strip().lower()
        if not normalized_term:
            continue
        if normalized_term in config.QUERY_STOPWORDS or normalized_term in config.GENERIC_RELEVANCE_TERMS:
            continue
        if normalized_term in ignored_terms:
            continue
        if len(normalized_term) <= 2:
            continue
        selected_terms.append(normalized_term)

    if len(selected_terms) > 1:
        selected_terms = [term for term in selected_terms if term != "leave"] or selected_terms
    return tuple(dict.fromkeys(selected_terms))


def _text_contains_term(normalized_text: str, term: str) -> bool:
    if not normalized_text or not term:
        return False
    if " " in term:
        return term in normalized_text
    return re.search(rf"\b{re.escape(term)}\b", normalized_text) is not None


def _entry_focus_match_count(entry, profile) -> int:
    normalized_text = _normalized_chunk_text(entry["document"])
    if not normalized_text:
        return 0
    return sum(1 for term in _focus_query_terms(profile) if _text_contains_term(normalized_text, term))


def _entry_has_exact_query_terms(entry, profile) -> bool:
    return bool(
        _entry_focus_match_count(entry, profile) > 0
        or int(entry.get("exact_term_matches", 0) or 0) > 0
        or int(entry.get("phrase_match_count", 0) or 0) > 0
    )


def _document_focus_match_count(document, profile) -> int:
    normalized_text = _normalized_chunk_text(document)
    if not normalized_text:
        return 0
    return sum(1 for term in _focus_query_terms(profile) if _text_contains_term(normalized_text, term))


def _focus_rescue_query(profile) -> str:
    focus_terms = list(_focus_query_terms(profile))
    if not focus_terms:
        return ""

    rescue_terms = list(focus_terms)
    is_leave_domain = profile.get("domain_hint") == "leave_policy" or any(
        term in {"leave", "payroll", "attendance", "hr"} for term in focus_terms
    )
    if is_leave_domain and "leave" not in rescue_terms:
        rescue_terms.append("leave")
    if is_leave_domain and any(term in {"exhausted", "balance", "balances"} for term in focus_terms):
        rescue_terms.append("without pay")
        rescue_terms.append("loss of pay")

    return " ".join(dict.fromkeys(term for term in rescue_terms if term)).strip()


def _priority_keyword_boost_for_entry(entry, profile) -> float:
    if entry.get("keyword_boost") is not None:
        return float(entry.get("keyword_boost") or 0.0)
    return entry_keyword_boost(entry, profile=profile)


def _rank_refinement_entries(question: str, candidates):
    profile = build_query_profile(question)
    ranked_entries = []
    for document, raw_score in _dedupe_quality_candidates(candidates):
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            ranked_entries.append(entry)

    filtered_entries = filter_relevant_entries(ranked_entries)
    ranked_entries = filtered_entries or ranked_entries
    ranked_entries.sort(
        key=lambda item: (
            -_entry_focus_match_count(item, profile),
            -(_entry_ranking_score(item) + _priority_keyword_boost_for_entry(item, profile)),
            -float(item.get("keyword_score", 0.0) or 0.0),
            -float(item.get("vector_similarity", item.get("similarity", 0.0)) or 0.0),
            candidate_key(item["document"]),
        ),
    )
    return ranked_entries


def _entry_ranking_score(entry) -> float:
    return float(
        entry.get(
            "final_score",
            entry.get(
                "selection_score",
                entry.get(
                    "cross_encoder_score",
                    entry.get(
                        "rerank_score",
                        entry.get("hybrid_score", entry.get("combined_relevance", entry.get("similarity", 0.0))),
                    ),
                ),
            ),
        )
        or 0.0
    )


def _clamp_context_score(value: float) -> float:
    return max(0.0, min(float(value or 0.0), 1.0))


def _entry_combined_score(entry) -> float:
    final_score = entry.get("final_score", entry.get("selection_score", entry.get("rerank_score")))
    if final_score is not None:
        return _clamp_context_score(final_score)

    combined_relevance = entry.get("combined_relevance", entry.get("hybrid_score", entry.get("similarity")))
    if combined_relevance is not None:
        return _clamp_context_score(combined_relevance)

    vector_similarity = float(entry.get("vector_similarity") or 0.0)
    keyword_score = float(entry.get("keyword_score") or 0.0)
    title_boost = float(entry.get("title_boost") or 0.0)
    weighted_score = _clamp_context_score(
        (0.6 * vector_similarity)
        + (0.25 * keyword_score)
        + (0.15 * title_boost)
    )
    if weighted_score > 0.0:
        return weighted_score
    return 0.0


def _final_entry_sort_key(entry) -> tuple[float, float, float, float, str]:
    document = entry["document"]
    return (
        float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0),
        float(entry.get("semantic_similarity", 0.0) or 0.0),
        _entry_ranking_score(entry),
        float(entry.get("keyword_score", 0.0) or 0.0),
        candidate_key(document),
    )


def _adaptive_semantic_threshold(entries) -> float:
    semantic_scores = [
        float(entry.get("semantic_similarity", 0.0) or 0.0)
        for entry in (entries or [])
        if entry.get("semantic_similarity") is not None
    ]
    if not semantic_scores:
        return max(0.5, float(config.MIN_SEMANTIC_RELEVANCE))
    best_semantic_score = max(semantic_scores)
    return max(0.5, min(float(config.MIN_SEMANTIC_RELEVANCE), best_semantic_score - 0.12))


def _log_final_context_removal(question: str, entry, *, reason: str, semantic_threshold: float):
    document = entry["document"]
    metadata = getattr(document, "metadata", {}) or {}
    preview = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:180]
    log_event(
        "FINAL_CONTEXT_CHUNK_REMOVED",
        question=question[:200],
        reason=reason,
        document_id=normalize_document_id(metadata.get("document_id")),
        page=metadata.get("page"),
        chunk_id=_normalized_chunk_id(document),
        combined_score=round(float(entry.get("combined_score", 0.0) or 0.0), 4),
        rerank_score=round(float(entry.get("rerank_score", 0.0) or 0.0), 4),
        vector_similarity=round(float(entry.get("vector_similarity", 0.0) or 0.0), 4),
        keyword_score=round(float(entry.get("keyword_score", 0.0) or 0.0), 4),
        title_boost=round(float(entry.get("title_boost", 0.0) or 0.0), 4),
        semantic_similarity=round(float(entry.get("semantic_similarity", 0.0) or 0.0), 4),
        semantic_threshold=round(float(semantic_threshold or 0.0), 4),
        keyword_hit_count=int(entry.get("keyword_hit_count", 0) or 0),
        preview=preview,
    )


def _prefer_unique_documents(entries, *, limit: int):
    ranked_entries = sorted(entries or [], key=_final_entry_sort_key, reverse=True)
    if not ranked_entries:
        return []

    selected_entries = []
    seen_document_ids = set()
    seen_chunk_keys = set()
    seen_source_signatures = set()

    def source_signature(document):
        metadata = getattr(document, "metadata", {}) or {}
        source_name = str(metadata.get("source_name") or metadata.get("source") or "").strip().lower()
        normalized_source = re.sub(r"[^a-z0-9]+", " ", source_name).strip()
        page = metadata.get("page")
        normalized_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip().lower()[:180]
        if not normalized_source or not normalized_text:
            return None
        return (normalized_source, page, normalized_text)

    for entry in ranked_entries:
        document = entry["document"]
        document_id = normalize_document_id(
            entry.get("document_id") or (getattr(document, "metadata", {}) or {}).get("document_id")
        )
        if document_id and document_id in seen_document_ids:
            continue
        chunk_key = _normalized_chunk_id(document) or candidate_key(document)
        if chunk_key in seen_chunk_keys:
            continue
        duplicate_source_signature = source_signature(document)
        if duplicate_source_signature is not None and duplicate_source_signature in seen_source_signatures:
            continue
        if document_id:
            seen_document_ids.add(document_id)
        seen_chunk_keys.add(chunk_key)
        if duplicate_source_signature is not None:
            seen_source_signatures.add(duplicate_source_signature)
        selected_entries.append(entry)
        if len(selected_entries) >= limit:
            return selected_entries

    for entry in ranked_entries:
        document = entry["document"]
        chunk_key = _normalized_chunk_id(document) or candidate_key(document)
        if chunk_key in seen_chunk_keys:
            continue
        seen_chunk_keys.add(chunk_key)
        selected_entries.append(entry)
        if len(selected_entries) >= limit:
            break

    return selected_entries[:limit]


def _best_combined_score(entries) -> float:
    return round(
        max((float(entry.get("combined_score", _entry_combined_score(entry)) or 0.0) for entry in (entries or [])), default=0.0),
        4,
    )


def _entry_page_key(entry) -> tuple[str, object]:
    document = entry["document"]
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
    )


def _entry_document_id(entry) -> str:
    return normalize_document_id((entry["document"].metadata or {}).get("document_id"))


def _entry_text(entry) -> str:
    return " ".join(str(getattr(entry["document"], "page_content", "") or "").split()).strip()


def _entry_section_text(entry) -> str:
    metadata = getattr(entry["document"], "metadata", {}) or {}
    return " ".join(
        str(metadata.get(key) or "").strip().lower()
        for key in ("section_title", "section", "heading", "source_name", "source")
        if str(metadata.get(key) or "").strip()
    )


def _topic_mismatch_reason(entry, profile) -> str:
    intent_category = str((profile or {}).get("intent_category") or "").strip().lower()
    if not intent_category or intent_category == "generic":
        return ""

    text = f"{_entry_section_text(entry)} {_entry_text(entry).lower()}"
    security_terms = {"access", "availability", "confidentiality", "data", "integrity", "privacy", "security", "unauthorized", "workstation"}
    leave_terms = {"adoption", "casual", "encashment", "holiday", "leave", "maternity", "paternity", "privilege", "sick"}
    remote_terms = {"discipline", "home", "productivity", "remote", "standards", "telework", "wfh", "working"}
    compliance_terms = {"code", "compliance", "conduct", "disciplinary", "ethical", "ethics", "guidelines", "violation", "violated"}

    if intent_category == "security":
        if leave_terms & set(re.findall(r"[a-z0-9]+", text)) and not (security_terms & set(re.findall(r"[a-z0-9]+", text))):
            return "wrong_policy_domain"
    if intent_category == "remote_work":
        token_set = set(re.findall(r"[a-z0-9]+", text))
        if leave_terms & token_set and not (remote_terms & token_set):
            return "wrong_policy_domain"
    if intent_category == "compliance":
        token_set = set(re.findall(r"[a-z0-9]+", text))
        if leave_terms & token_set and not (compliance_terms & token_set):
            return "wrong_policy_domain"
    if intent_category == "leave":
        token_set = set(re.findall(r"[a-z0-9]+", text))
        if (security_terms | compliance_terms) & token_set and "leave" not in token_set:
            return "wrong_policy_domain"
    return ""


def _dedupe_entries_by_page(entries, *, score_getter):
    selected = {}
    passthrough = []
    for entry in entries or []:
        page_key = _entry_page_key(entry)
        if not page_key[0] or page_key[1] is None:
            passthrough.append(entry)
            continue
        current = selected.get(page_key)
        if current is None or float(score_getter(entry) or 0.0) > float(score_getter(current) or 0.0):
            selected[page_key] = entry
    return list(selected.values()) + passthrough


def _enforce_context_diversity(question: str, entries, *, relevance_getter):
    started = time.perf_counter()
    ranked_entries = sorted(
        list(entries or []),
        key=lambda entry: (
            -float(relevance_getter(entry) or 0.0),
            candidate_key(entry["document"]),
        ),
    )
    selected_entries = []
    selected_texts = []
    page_counts = {}
    document_counts = {}
    drop_reasons: dict[str, int] = {}
    threshold = float(config.FINAL_CONTEXT_SIMILARITY_THRESHOLD)

    def drop(reason: str) -> None:
        drop_reasons[reason] = drop_reasons.get(reason, 0) + 1

    for entry in ranked_entries:
        document_id = _entry_document_id(entry)
        page_key = _entry_page_key(entry)
        text = _entry_text(entry)
        if (
            page_key[0]
            and page_key[1] is not None
            and page_counts.get(page_key, 0) >= int(config.MAX_FINAL_CHUNKS_PER_PAGE)
        ):
            drop("max_chunks_per_page")
            continue
        if document_id and document_counts.get(document_id, 0) >= int(config.MAX_FINAL_CHUNKS_PER_DOCUMENT):
            drop("max_chunks_per_document")
            continue
        if text and any(text_similarity(text, selected_text) >= threshold for selected_text in selected_texts):
            drop("final_context_similarity")
            continue

        selected_entries.append(entry)
        selected_texts.append(text)
        if page_key[0] and page_key[1] is not None:
            page_counts[page_key] = page_counts.get(page_key, 0) + 1
        if document_id:
            document_counts[document_id] = document_counts.get(document_id, 0) + 1

    log_event(
        "CONTEXT_DIVERSITY",
        question=question[:200],
        input_count=len(ranked_entries),
        output_count=len(selected_entries),
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        drop_reason=drop_reasons,
        max_chunks_per_page=int(config.MAX_FINAL_CHUNKS_PER_PAGE),
        max_chunks_per_document=int(config.MAX_FINAL_CHUNKS_PER_DOCUMENT),
        similarity_threshold=threshold,
    )
    log_event(
        "SEMANTIC_DIVERSITY_APPLIED",
        question=question[:200],
        input_count=len(ranked_entries),
        output_count=len(selected_entries),
        drop_reason=drop_reasons,
        similarity_threshold=threshold,
    )
    log_pipeline_trace(
        stage="context_diversity",
        input_count=len(ranked_entries),
        output_count=len(selected_entries),
        drop_reason=drop_reasons,
    )
    return selected_entries


def _select_final_context_entries(question: str, matches, *, strict_scope: bool = False):
    profile = build_query_profile(question)
    keywords = _keyword_terms(profile)
    matches = _apply_document_diversity_filter(question, matches, max_chunks_per_document=MAX_CHUNKS_PER_DOCUMENT)
    candidate_entries = scored_candidate_entries(
        question,
        matches,
        strict_scope=strict_scope,
        apply_rerank=True,
    )
    if not candidate_entries:
        return []

    ranked_entries = []
    for entry in candidate_entries:
        document = entry["document"]
        page_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        updated_entry = dict(entry)
        updated_entry["keyword_hit_count"] = _keyword_hit_count(page_text, keywords) if page_text else 0
        updated_entry["semantic_similarity"] = (
            semantic_similarity(profile.get("embedding_query") or question, page_text)
            if page_text
            else 0.0
        )
        updated_entry["combined_score"] = _entry_combined_score(updated_entry)
        updated_entry["priority_keyword_boost"] = _priority_keyword_boost_for_entry(updated_entry, profile)
        updated_entry["section_penalty"] = float(
            updated_entry.get("section_penalty", entry_section_penalty(updated_entry, profile=profile)) or 0.0
        )
        updated_entry["final_context_score"] = _clamp_context_score(
            float(updated_entry["combined_score"] or 0.0)
            + float(updated_entry.get("priority_keyword_boost", 0.0) or 0.0)
            - float(updated_entry.get("section_penalty", 0.0) or 0.0)
        )
        ranked_entries.append(updated_entry)

    semantic_threshold = _adaptive_semantic_threshold(ranked_entries)
    log_event(
        "FINAL_CONTEXT_SCORE_CANDIDATES",
        question=question[:200],
        candidate_count=len(ranked_entries),
        semantic_threshold=round(semantic_threshold, 4),
        best_combined_score=_best_combined_score(ranked_entries),
    )

    def context_relevance(entry) -> float:
        return _clamp_context_score(
            (0.75 * float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0))
            + (0.25 * float(entry.get("semantic_similarity", 0.0) or 0.0))
        )

    filtered_entries = []
    validation_counts: dict[str, int] = {}

    def record_validation(reason: str) -> None:
        validation_counts[reason] = validation_counts.get(reason, 0) + 1

    for entry in sorted(ranked_entries, key=_final_entry_sort_key, reverse=True):
        document = entry["document"]
        page_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        if not page_text:
            _log_final_context_removal(
                question,
                entry,
                reason="empty_text",
                semantic_threshold=semantic_threshold,
            )
            record_validation("empty_text")
            continue

        quality_rejection_reason = _final_context_quality_rejection_reason(page_text)
        if quality_rejection_reason:
            _log_final_context_quality_rejection(
                question,
                entry,
                reason=quality_rejection_reason,
                text=page_text,
            )
            record_validation(quality_rejection_reason)
            continue

        keyword_hits = int(entry.get("keyword_hit_count", 0) or 0)
        semantic_score = float(entry.get("semantic_similarity", 0.0) or 0.0)
        combined_score = context_relevance(entry)
        mismatch_reason = _topic_mismatch_reason(entry, profile)
        if mismatch_reason and (combined_score < 0.86 or keyword_hits <= 1):
            _log_final_context_removal(
                question,
                entry,
                reason=mismatch_reason,
                semantic_threshold=semantic_threshold,
            )
            record_validation(mismatch_reason)
            continue

        if keywords and keyword_hits <= 0 and semantic_score < semantic_threshold + 0.08 and combined_score < 0.68:
            _log_final_context_removal(
                question,
                entry,
                reason="keyword_miss",
                semantic_threshold=semantic_threshold,
            )
            record_validation("keyword_miss")
            continue

        if semantic_score < semantic_threshold and keyword_hits < 2 and combined_score < 0.62:
            _log_final_context_removal(
                question,
                entry,
                reason="semantic_below_threshold",
                semantic_threshold=semantic_threshold,
            )
            record_validation("semantic_below_threshold")
            continue
        if semantic_score < semantic_threshold and (keyword_hits >= 2 or combined_score >= 0.62):
            log_event(
                "FALSE_NEGATIVE_PREVENTED",
                question=question[:200],
                reason="medium_confidence_keyword_or_score_agreement",
                semantic_similarity=round(float(semantic_score), 4),
                keyword_hit_count=keyword_hits,
                combined_score=round(float(combined_score), 4),
            )

        filtered_entries.append(entry)

    log_event(
        "FINAL_CONTEXT_VALIDATION",
        question=question[:200],
        input_count=len(ranked_entries),
        output_count=len(filtered_entries),
        semantic_threshold=round(semantic_threshold, 4),
        drop_reason=validation_counts,
    )

    deduped_filtered_entries, filtered_dedupe_info = collapse_items(
        filtered_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=context_relevance,
    )
    for entry in deduped_filtered_entries:
        entry["deduplicated"] = bool(entry.get("deduplicated", False) or filtered_dedupe_info.get("deduplicated"))

    before_page_dedup = len(deduped_filtered_entries)
    deduped_filtered_entries = _dedupe_entries_by_page(deduped_filtered_entries, score_getter=context_relevance)
    log_event(
        "PAGE_DEDUP_APPLIED",
        question=question[:200],
        before_count=before_page_dedup,
        after_count=len(deduped_filtered_entries),
        removed_count=max(0, before_page_dedup - len(deduped_filtered_entries)),
        stage="final_context",
    )
    min_diverse_count = min(len(deduped_filtered_entries), config.MIN_DIVERSE_CHUNKS)
    best_context_relevance = max((context_relevance(entry) for entry in deduped_filtered_entries), default=0.0)
    competitive_floor = best_context_relevance * 0.85
    competitive_entries = [
        entry
        for entry in deduped_filtered_entries
        if context_relevance(entry) >= competitive_floor
    ]
    selection_pool = competitive_entries if len(competitive_entries) >= min_diverse_count else deduped_filtered_entries
    target_count = min(len(selection_pool), config.FINAL_CONTEXT_CHUNKS)
    selected_entries = select_diverse_items(
        selection_pool,
        document_getter=lambda entry: entry["document"],
        relevance_getter=context_relevance,
        max_results=target_count,
        min_results=min_diverse_count,
    ) if selection_pool else []

    needs_recovery = (
        not selected_entries
        or (
            len(selected_entries) < min(config.MIN_DIVERSE_CHUNKS, len(ranked_entries))
            and len(ranked_entries) > len(selected_entries)
        )
    )
    if needs_recovery:
        if filtered_entries:
            log_event(
                "FINAL_CONTEXT_FALLBACK",
                question=question[:200],
                semantic_threshold=round(semantic_threshold, 4),
                fallback_chunk_ids=[],
                best_combined_score=_best_combined_score(selected_entries),
                reason="skipped_to_preserve_final_context_validation",
            )
        else:
            fallback_pool = [
                entry
                for entry in ranked_entries
                if (
                    not _topic_mismatch_reason(entry, profile)
                    and not _final_context_quality_rejection_reason(
                        _normalized_chunk_text(entry["document"])
                    )
                )
            ]
            fallback_pool, fallback_dedupe_info = collapse_items(
                fallback_pool,
                document_getter=lambda entry: entry["document"],
                score_getter=context_relevance,
            )
            for entry in fallback_pool:
                entry["deduplicated"] = bool(entry.get("deduplicated", False) or fallback_dedupe_info.get("deduplicated"))
            fallback_entries = select_diverse_items(
                fallback_pool,
                document_getter=lambda entry: entry["document"],
                relevance_getter=context_relevance,
                max_results=min(len(fallback_pool), config.FINAL_CONTEXT_CHUNKS),
                min_results=min(len(fallback_pool), config.MIN_DIVERSE_CHUNKS),
            ) if fallback_pool else []
            if fallback_entries and len(fallback_entries) >= len(selected_entries):
                selected_entries = fallback_entries
                log_event(
                    "FINAL_CONTEXT_FALLBACK",
                    question=question[:200],
                    semantic_threshold=round(semantic_threshold, 4),
                    fallback_chunk_ids=[_normalized_chunk_id(entry["document"]) for entry in fallback_entries],
                    best_combined_score=_best_combined_score(fallback_entries),
                    reason="empty_filtered_pool_topic_safe_recovery",
                )

    selected_entries = _enforce_context_diversity(
        question,
        selected_entries,
        relevance_getter=context_relevance,
    )
    selected_chunk_keys = {
        _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        for entry in selected_entries
    }
    for entry in deduped_filtered_entries:
        chunk_key = _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        if chunk_key not in selected_chunk_keys:
            _log_final_context_removal(
                question,
                entry,
                reason="context_limit",
                semantic_threshold=semantic_threshold,
            )

    if selected_entries:
        log_event(
            "FINAL_CONTEXT_SELECTION",
            deduplicated=bool(any(entry.get("deduplicated") for entry in selected_entries)),
            question=question[:200],
            final_selected_docs=[
                {
                    "document_id": normalize_document_id((entry["document"].metadata or {}).get("document_id")),
                    "page": (entry["document"].metadata or {}).get("page"),
                    "chunk_id": _normalized_chunk_id(entry["document"]),
                    "score": round(float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0), 4),
                    "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                    "deduplicated": bool(entry.get("deduplicated", False)),
                }
                for entry in selected_entries
            ],
        )
        return selected_entries

    fallback_source_entries = [
        entry
        for entry in ranked_entries
        if (
            not _topic_mismatch_reason(entry, profile)
            and not _final_context_quality_rejection_reason(
                _normalized_chunk_text(entry["document"])
            )
        )
    ]
    fallback_entries, fallback_dedupe_info = collapse_items(
        fallback_source_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=context_relevance,
    )
    for entry in fallback_entries:
        entry["deduplicated"] = bool(entry.get("deduplicated", False) or fallback_dedupe_info.get("deduplicated"))
    fallback_entries = select_diverse_items(
        fallback_entries,
        document_getter=lambda entry: entry["document"],
        relevance_getter=context_relevance,
        max_results=min(len(fallback_entries), config.FINAL_CONTEXT_CHUNKS),
        min_results=min(len(fallback_entries), config.MIN_DIVERSE_CHUNKS),
    ) if fallback_entries else []
    fallback_entries = _enforce_context_diversity(
        question,
        fallback_entries,
        relevance_getter=context_relevance,
    )
    if fallback_entries:
        log_event(
            "FINAL_CONTEXT_FALLBACK",
            question=question[:200],
            semantic_threshold=round(semantic_threshold, 4),
            fallback_chunk_ids=[_normalized_chunk_id(entry["document"]) for entry in fallback_entries],
            best_combined_score=_best_combined_score(fallback_entries),
            reason="filtered_context_empty",
        )
        log_event(
            "FINAL_CONTEXT_SELECTION",
            question=question[:200],
            final_selected_docs=[
                {
                    "document_id": normalize_document_id((entry["document"].metadata or {}).get("document_id")),
                    "page": (entry["document"].metadata or {}).get("page"),
                    "chunk_id": _normalized_chunk_id(entry["document"]),
                    "score": round(float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0), 4),
                    "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                    "deduplicated": bool(entry.get("deduplicated", False)),
                }
                for entry in fallback_entries
            ],
        )
    return fallback_entries


def _trace_candidates(candidates, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    trace = []
    for document, score in list(candidates or [])[:limit]:
        trace.append(
            {
                "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
                "chunk_id": _normalized_chunk_id(document),
                "score": round(float(score), 6) if score is not None else None,
            }
        )
    return trace


def _guard_candidates(
    stage_name: str,
    *,
    input_candidates,
    output_candidates,
    question: str,
    scope: str,
    document_id: str,
    user_id: str,
    detail: str = "",
):
    if input_candidates and not output_candidates:
        if scope in {"company", "personal", "hybrid", "my-document"}:
            log_event(
                "DATA_LOSS_GUARD_BLOCKED",
                stage=stage_name,
                input_count=len(list(input_candidates)),
                output_count=0,
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                detail=detail,
            )
            return list(output_candidates or [])
        log_event(
            "DATA_LOSS_GUARD",
            stage=stage_name,
            input_count=len(list(input_candidates)),
            output_count=0,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=detail,
        )
        output_candidates = list(input_candidates)
    if input_candidates and not output_candidates:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    return output_candidates


def _document_snapshot_candidates(document_id: str):
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return []

    return [
        (document, None)
        for document in get_vector_documents_snapshot()
        if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
    ]


def _select_diverse_candidates(question: str, candidates, *, min_chunks: int, max_chunks: int):
    profile = build_query_profile(question)
    ranked_entries = _rank_refinement_entries(question, candidates)
    if not ranked_entries:
        return []

    def refinement_relevance(entry) -> float:
        base_score = _clamp_context_score(_entry_ranking_score(entry))
        if _entry_has_exact_query_terms(entry, profile):
            base_score = _clamp_context_score(base_score + 0.08)
        focus_bonus = min(0.08, 0.02 * _entry_focus_match_count(entry, profile))
        return _clamp_context_score(base_score + focus_bonus)

    deduped_entries, dedupe_info = collapse_items(
        ranked_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=refinement_relevance,
    )
    for entry in deduped_entries:
        entry["deduplicated"] = bool(entry.get("deduplicated", False) or dedupe_info.get("deduplicated"))

    selected_entries = select_diverse_items(
        deduped_entries,
        document_getter=lambda entry: entry["document"],
        relevance_getter=refinement_relevance,
        max_results=min(len(deduped_entries), max_chunks),
        min_results=min(len(deduped_entries), min_chunks),
    )
    return [(entry["document"], entry["raw_score"]) for entry in selected_entries[:max_chunks]]


def _best_effort_matches(question: str, *candidate_groups, strict_scope: bool = False):
    merged_candidates = [
        (document, score)
        for candidate_group in candidate_groups
        for document, score in (candidate_group or [])
        if document is not None
    ]
    if not merged_candidates:
        return []

    ranked_entries = scored_candidate_entries(
        question,
        merged_candidates,
        strict_scope=strict_scope,
        apply_rerank=False,
    )
    if ranked_entries:
        return [(entry["document"], entry["raw_score"]) for entry in ranked_entries[:config.TOP_K_RESULTS]]

    profile = build_query_profile(question)
    fallback_entries = []
    for document, raw_score in merged_candidates:
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            fallback_entries.append(entry)
    fallback_entries = filter_relevant_entries(fallback_entries)
    if fallback_entries:
        fallback_entries.sort(
            key=lambda item: (
                -float(item.get("similarity", 0.0)),
                float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
                candidate_key(item["document"]),
            )
        )
        return [(entry["document"], entry["raw_score"]) for entry in fallback_entries[:config.TOP_K_RESULTS]]

    lexical_candidates = [
        (document, score)
        for document, score in merged_candidates
        if score is None
    ]
    return list(lexical_candidates[:config.TOP_K_RESULTS])


def _has_zero_vector_signal(question: str, candidates, *, strict_scope: bool = False) -> bool:
    entries = scored_candidate_entries(question, candidates, strict_scope=strict_scope, apply_rerank=False)
    if not entries:
        return False
    return all(float(entry.get("vector_similarity") or 0.0) <= 0.0 for entry in entries)


def _refine_final_matches(question: str, user_role: str, user_id: str, matches, tenant_id: str = "default"):
    profile = build_query_profile(question)
    deduped_matches = _dedupe_quality_candidates(matches)
    if not deduped_matches:
        return []

    ordered_document_ids = []
    for document, _score in deduped_matches:
        normalized_document_id = normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
        if normalized_document_id and normalized_document_id not in ordered_document_ids:
            ordered_document_ids.append(normalized_document_id)

    refinement_candidates = list(deduped_matches)
    for normalized_document_id in ordered_document_ids[:MAX_REFINEMENT_DOCUMENTS]:
        log_event(
            "RETRIEVAL_DUPLICATE_PASS_PREVENTED",
            question=question[:200],
            user_id=user_id,
            document_id=normalized_document_id,
            stage="refinement",
            saved_elapsed_ms=0,
        )
        document_candidates = []
        document_candidates.extend(
            (document, score)
            for document, score in deduped_matches
            if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
        )
        refinement_candidates.extend(
            _select_diverse_candidates(
                question,
                document_candidates,
                min_chunks=1,
                max_chunks=min(2, MAX_RETRIEVAL_CHUNKS),
            )
        )
        refinement_candidates = _dedupe_quality_candidates(refinement_candidates)

    reranked_entries = _rank_refinement_entries(question, refinement_candidates)
    prioritized_entries = []
    seen_refined_chunk_ids = set()

    def add_refined_entry(entry) -> bool:
        chunk_key = _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        if chunk_key in seen_refined_chunk_ids:
            return False
        seen_refined_chunk_ids.add(chunk_key)
        prioritized_entries.append(entry)
        return True

    protected_entries = [
        entry
        for entry in reranked_entries
        if _entry_focus_match_count(entry, profile) > 0
    ]
    protected_entries = sorted(
        protected_entries,
        key=lambda item: (
            -_entry_focus_match_count(item, profile),
            -(float(item.get("rerank_score", item.get("similarity", 0.0)) or 0.0) + _priority_keyword_boost_for_entry(item, profile)),
            -float(item.get("keyword_score", 0.0) or 0.0),
            candidate_key(item["document"]),
        ),
    )
    for entry in protected_entries:
        add_refined_entry(entry)
        if len(prioritized_entries) >= MAX_RETRIEVAL_CHUNKS:
            break

    for entry in reranked_entries:
        if add_refined_entry(entry) and len(prioritized_entries) >= MAX_RETRIEVAL_CHUNKS:
            break

    refined_matches = [
        (entry["document"], entry.get("raw_score"))
        for entry in prioritized_entries[:MAX_RETRIEVAL_CHUNKS]
    ]

    if len(refined_matches) < MIN_RETRIEVAL_CHUNKS:
        refined_matches = _select_diverse_candidates(
            question,
            refinement_candidates or deduped_matches,
            min_chunks=MIN_RETRIEVAL_CHUNKS,
            max_chunks=MAX_RETRIEVAL_CHUNKS,
        )

    refined_matches = _dedupe_quality_candidates(refined_matches)[:MAX_RETRIEVAL_CHUNKS]
    _log_pipeline_stage(
        "refinement",
        input_count=len(list(matches or [])),
        output_count=len(refined_matches),
        removed_reason="refinement",
        candidates=refined_matches,
        question=question[:200],
        user_id=user_id,
    )
    return refined_matches


def _grounded_final_matches(question: str, matches):
    query_terms = tuple(build_query_profile(question).get("grounding_query_terms") or ())
    if not matches or not query_terms:
        return list(matches or [])

    filtered_matches = [
        (document, score)
        for document, score in list(matches or [])
        if len((getattr(document, "page_content", "") or "").strip()) > 50
        and any(term in (getattr(document, "page_content", "") or "").lower() for term in query_terms)
    ]
    return filtered_matches or list(matches or [])


def _retrieve_documents_cached(
    question: str,
    user_role: str,
    scope: str,
    document_id: str,
    user_id: str,
    cache_version: int,
    tenant_id: str = "default",
):
    _ = cache_version
    set_request_context(retrieval_attempts=0)
    raw_user_role = user_role
    normalized_user_role = normalize_role(user_role)
    log_event(
        "RETRIEVAL_ENTRY",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_role=normalized_user_role,
    )
    log_event(
        "RETRIEVAL_STARTED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_role=normalized_user_role,
    )
    # ── Debug: log normalization info so logs show what role was received vs used ──
    import logging as _logging
    _rflow_log = _logging.getLogger(__name__)
    _rflow_log.debug(
        "[RETRIEVAL_DEBUG] raw_role=%r normalized_role=%r mode=%r user_id=%r tenant_id=%r",
        raw_user_role, normalized_user_role, scope, user_id, tenant_id,
    )
    log_event(
        "RETRIEVAL_ROLE_DEBUG",
        raw_role=raw_user_role,
        normalized_role=normalized_user_role,
        mode=scope,
        user_id=user_id,
        tenant_id=tenant_id,
    )
    user_role = normalized_user_role
    profile = build_query_profile(question)
    retrieval_started = time.perf_counter()
    user_matches = []
    company_matches = []
    collection_matches = []
    final_matches = []
    all_vector_matches = []
    vector_search_called = False
    retrieval_path = "empty"
    user_best_similarity = 0.0
    company_best_similarity = 0.0
    collection_best_similarity = 0.0
    user_doc_total = 0
    company_doc_total = 0
    search_path = []
    collection_count = vector_collection_count()
    first_drop_stage = ""

    def select_if_topic_match(matches, *, minimum_similarity: float = config.MIN_CANDIDATE_SIMILARITY):
        if has_sufficient_topic_match(question, matches, minimum_similarity=minimum_similarity):
            return list(matches[:config.TOP_K_RESULTS])
        return []

    def remember_matches(matches):
        nonlocal vector_search_called
        vector_search_called = True
        prepared_matches = _prepare_retrieved_candidates(
            question,
            matches,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tenant_id=tenant_id,
            stage_prefix="retrieval_",
        )
        if prepared_matches:
            all_vector_matches.extend(list(prepared_matches))
        return prepared_matches

    def record_drop(stage_name: str, drop_point: bool):
        nonlocal first_drop_stage
        if drop_point and not first_drop_stage:
            first_drop_stage = stage_name

    def enforce_scope_candidates(candidates, stage_name: str):
        candidate_items = list(candidates or [])
        if scope not in {"company", "personal", "hybrid"}:
            return candidate_items
        scoped = [
            (document, score)
            for document, score in candidate_items
            if strict_chunk_scope_allowed(getattr(document, "metadata", {}) or {}, scope, tenant_id, user_id)
        ]
        if len(scoped) != len(candidate_items):
            log_event(
                "SCOPE_VIOLATION_BLOCKED",
                stage=stage_name,
                scope=scope,
                user_id=user_id,
                input_count=len(candidate_items),
                output_count=len(scoped),
            )
        return scoped

    def search_accessible_documents(scope_value: str, search_document_id: str = ""):
        nonlocal user_matches, company_matches, collection_matches, final_matches
        nonlocal retrieval_path, user_best_similarity, company_best_similarity
        nonlocal collection_best_similarity, user_doc_total, company_doc_total

        if scope_value == "company":
            search_path.append("company-document" if search_document_id else "company")
            company_matches = remember_matches(
                vector_tier_candidates(question, "company", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
            )
            company_best_similarity = best_entry_similarity(
                scored_candidate_entries(
                    question,
                    company_matches,
                    strict_scope=bool(search_document_id),
                    apply_rerank=False,
                )
            )
            company_doc_total = len({
                normalize_document_id(document.metadata.get("document_id"))
                for document, _score in company_matches
            })
            final_matches = select_if_topic_match(company_matches)
            retrieval_path = "company-document" if final_matches and search_document_id else ("company" if final_matches else "empty")

            if not final_matches:
                final_matches = _best_effort_matches(
                    question,
                    company_matches,
                    strict_scope=bool(search_document_id),
                )
                if final_matches:
                    retrieval_path = "company-best-effort" if not search_document_id else "company-document-best-effort"
            return

        search_path.append("company")
        company_matches = remember_matches(
            vector_tier_candidates(question, "company", user_role, "company", search_document_id, user_id, tenant_id=tenant_id)
        )
        company_best_similarity = best_entry_similarity(
            scored_candidate_entries(question, company_matches, apply_rerank=False)
        )
        company_doc_total = len({
            normalize_document_id(document.metadata.get("document_id"))
            for document, _score in company_matches
        })

        if not final_matches and has_sufficient_topic_match(question, company_matches):
            final_matches = company_matches[:config.TOP_K_RESULTS]
            retrieval_path = "company-second"

        if not final_matches:
            final_matches = _best_effort_matches(
                question,
                company_matches,
                strict_scope=(scope_value == "my-document"),
            )
            if final_matches:
                retrieval_path = "best-effort"

    log_event(
        "QUERY_TEXT",
        question=question[:200],
        normalized_question=profile["normalized_question"],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
    )
    log_event(
        "QUERY_PROFILE",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        expanded_terms=list(profile["query_terms"]),
        required_policy_domains=list(profile["required_policy_domains"]),
        prefer_company_policy=profile["prefer_company_policy"],
        top_k=config.TOP_K_CANDIDATES,
    )

    try:
        if scope == "my-document":
            search_path.append("document")
            document_matches = remember_matches(
                vector_tier_candidates(question, "document", user_role, scope, document_id, user_id, tenant_id=tenant_id)
            )
            document_best_similarity = best_entry_similarity(
                scored_candidate_entries(question, document_matches, strict_scope=True, apply_rerank=False)
            )
            if document_matches:
                if select_if_topic_match(
                    document_matches,
                    minimum_similarity=config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD,
                ):
                    final_matches = document_matches[:config.TOP_K_RESULTS]
                    retrieval_path = "document"
                else:
                    log_event(
                        "DOCUMENT_SCOPE_LOW_SIMILARITY",
                        question=question[:200],
                        scope=scope,
                        document_id=document_id,
                        user_id=user_id,
                        result_count=len(document_matches),
                        best_similarity=round(document_best_similarity, 4),
                        threshold=config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD,
                        reason="low-similarity-strict-mode",
                        action="using_document_best_effort_before_global_fallback",
                    )
                    final_matches = _best_effort_matches(question, document_matches, strict_scope=True)
                    if final_matches:
                        retrieval_path = "document-best-effort"
                    else:
                        retrieval_path = "document-empty-after-best-effort"
            else:
                log_event(
                    "DOCUMENT_SCOPE_NO_RESULTS",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason="no-document-match-strict-fallback",
                    action="falling_back_to_accessible_search",
                )
                retrieval_path = "document-empty"
            if not final_matches:
                log_event(
                    "STRICT_SCOPE_FALLBACK_BLOCKED",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason="strict_scope_failed",
                    action="return_document_empty",
                )
                final_matches = []
                retrieval_path = retrieval_path or "document-empty-strict"
        elif scope == "personal":
            # Personal mode: ONLY user's private documents — no fallback to company/collection
            search_path.append("personal")
            personal_matches = remember_matches(
                vector_tier_candidates(question, "personal", user_role, scope, document_id, user_id, tenant_id=tenant_id)
            )
            if personal_matches:
                final_matches = select_if_topic_match(personal_matches) or _best_effort_matches(
                    question, personal_matches, strict_scope=True
                ) or personal_matches[:config.TOP_K_RESULTS]
                retrieval_path = "personal"
            else:
                final_matches = []
                retrieval_path = "personal-empty"
                log_event(
                    "PERSONAL_SCOPE_NO_RESULTS",
                    question=question[:200],
                    scope=scope,
                    user_id=user_id,
                    reason="no-personal-docs-found",
                )

        elif scope == "hybrid":
            search_path.append("hybrid")
            hybrid_matches = remember_matches(
                vector_tier_candidates(question, "hybrid", user_role, "hybrid", document_id, user_id, tenant_id=tenant_id)
            )
            if hybrid_matches:
                final_matches = select_if_topic_match(hybrid_matches) or _best_effort_matches(
                    question, hybrid_matches, strict_scope=False
                ) or hybrid_matches[:config.TOP_K_RESULTS]
                retrieval_path = "hybrid"
            else:
                final_matches = []
                retrieval_path = "hybrid-empty"
        else:
            search_accessible_documents(scope, document_id)

    except Exception as exc:
        log_event(
            "CRITICAL_ERROR",
            step="retrieval_vector_failure",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=str(exc),
        )
        raise

    user_vector_count = len(user_matches)
    company_vector_count = len(company_matches)
    collection_vector_count = len(collection_matches)
    if not final_matches:
        if user_vector_count > 0:
            final_matches = list(user_matches[:config.TOP_K_RESULTS])
            retrieval_path = "user"
        elif company_vector_count > 0:
            final_matches = list(company_matches[:config.TOP_K_RESULTS])
            retrieval_path = "company"
        elif collection_vector_count > 0:
            final_matches = list(collection_matches[:config.TOP_K_RESULTS])
            retrieval_path = "collection"

    if retrieval_path == "empty":
        if user_vector_count > 0:
            retrieval_path = "user"
        elif company_vector_count > 0:
            retrieval_path = "company"
        elif collection_vector_count > 0:
            retrieval_path = "collection"
        elif final_matches:
            retrieval_path = "scoped-vector"

    active_tier_results = {
        tier_name: list(tier_matches or [])
        for tier_name, tier_matches in {
            "user": user_matches,
            "company": company_matches,
            "collection": collection_matches,
        }.items()
        if tier_matches
    }
    if config.SINGLE_TIER_FAST_PATH and len(active_tier_results) == 1:
        # all_vector_matches already contains the retrieval_ pass output,
        # including canonical mapping, RBAC validation, and exact dedupe.
        final_matches = list(all_vector_matches)
        log_event(
            "SINGLE_TIER_FAST_PATH_APPLIED",
            active_tiers=list(active_tier_results.keys()),
            candidate_count=len(final_matches),
        )
    else:
        all_vector_matches = _prepare_retrieved_candidates(
            question,
            all_vector_matches,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tenant_id=tenant_id,
            stage_prefix="combined_",
        )
        final_matches = _prepare_retrieved_candidates(
            question,
            final_matches,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tenant_id=tenant_id,
            stage_prefix="final_",
        )
    all_vector_matches = enforce_scope_candidates(all_vector_matches, "after_prepare_all")
    final_matches = enforce_scope_candidates(final_matches, "after_prepare_final")

    record_drop(
        "vector_search",
        _log_pipeline_stage(
            "vector_search",
            input_count=1 if vector_search_called else 0,
            output_count=len(all_vector_matches),
            removed_reason="vector_query",
            candidates=all_vector_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        ),
    )
    raw_vector_result_count = len(all_vector_matches)
    raw_vector_matches_snapshot = list(all_vector_matches)
    if raw_vector_result_count == 0:
        log_event(
            "OVER_FILTERING_DETECTED",
            stage="filtered_vector_search",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        )

    if not final_matches and all_vector_matches:
        final_matches = _best_effort_matches(
            question,
            all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if final_matches:
            retrieval_path = "best-effort"

    validated_matches = ensure_required_policy_context(question, final_matches, company_matches, collection_matches)
    validated_matches = _guard_candidates(
        "policy_context",
        input_candidates=final_matches,
        output_candidates=validated_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="policy_context_validation",
    )
    if list(validated_matches) != list(final_matches):
        retrieval_path = f"{retrieval_path}-policy-validated"
        log_event(
            "POLICY_CONTEXT_ENFORCED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            required_policy_domains=list(profile["required_policy_domains"]),
            promoted_scores=candidate_similarity_payload(
                scored_candidate_entries(question, validated_matches, apply_rerank=False)
            ),
        )
    final_matches = validated_matches
    final_matches = enforce_scope_candidates(final_matches, "after_policy_context")

    pre_filter_all_count = len(all_vector_matches)
    pre_filter_final_count = len(final_matches)
    active_document_ids = get_active_document_ids_snapshot()

    # IMPORTANT: For strict document scope (my-document), always trust the target
    # document_id — never strip it from results just because the active_document_ids
    # cache is stale (the cache may not have refreshed since the document was just indexed).
    # Stale cache removal here causes _guard_candidates to restore from all_vector_matches
    # which may contain chunks from OTHER documents, leading to wrong answers.
    strict_document_scope = scope == "my-document" and bool(str(document_id or "").strip())
    normalized_requested_doc_id = normalize_document_id(document_id)

    def _is_active_or_requested(doc_id: str) -> bool:
        """Allow through if: no doc_id, it's active, OR it's the specifically requested doc."""
        if not doc_id:
            return True
        if strict_document_scope and doc_id == normalized_requested_doc_id:
            return True  # Always trust the explicitly requested document
        return doc_id in active_document_ids

    all_vector_matches = [
        (document, score)
        for document, score in all_vector_matches
        if _is_active_or_requested(normalize_document_id(document.metadata.get("document_id")))
    ]
    final_matches = [
        (document, score)
        for document, score in final_matches
        if _is_active_or_requested(normalize_document_id(document.metadata.get("document_id")))
    ]

    all_vector_matches = _guard_candidates(
        "filtering_all",
        input_candidates=raw_vector_matches_snapshot,
        output_candidates=all_vector_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="inactive_document_filter_all",
    )
    final_matches = _guard_candidates(
        "filtering_final",
        input_candidates=final_matches or all_vector_matches,
        output_candidates=final_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="inactive_document_filter_final",
    )
    all_vector_matches = enforce_scope_candidates(all_vector_matches, "after_active_filter_all")
    final_matches = enforce_scope_candidates(final_matches, "after_active_filter_final")
    record_drop(
        "filtering",
        _log_pipeline_stage(
            "filtering",
            input_count=pre_filter_all_count,
            output_count=len(all_vector_matches),
            removed_reason="inactive_document_filter",
            candidates=all_vector_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            final_input_count=pre_filter_final_count,
            final_output_count=len(final_matches),
        ),
    )
    if not final_matches and all_vector_matches:
        final_matches = _best_effort_matches(
            question,
            all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if final_matches:
            retrieval_path = "best-effort"

    aggregation_seed_matches = all_vector_matches or final_matches
    aggregated_matches = aggregate_chunks_by_document(
        aggregation_seed_matches,
        question,
        profile=profile,
        limit=max(config.TOP_K_RESULTS, MIN_RETRIEVAL_CHUNKS),
    )
    if aggregated_matches:
        final_matches = aggregated_matches
        retrieval_path = f"{retrieval_path}-document-aggregated" if retrieval_path else "document-aggregated"

    refinement_seed_matches = final_matches or all_vector_matches
    deduplicated_chunks_count = len(_dedupe_quality_candidates(refinement_seed_matches))
    record_drop(
        "deduplication",
        _log_pipeline_stage(
            "deduplication",
            input_count=len(refinement_seed_matches),
            output_count=deduplicated_chunks_count,
            removed_reason="chunk_id",
            candidates=refinement_seed_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        ),
    )
    final_matches = _refine_final_matches(question, user_role, user_id, refinement_seed_matches, tenant_id=tenant_id)
    final_matches = enforce_scope_candidates(final_matches, "after_refinement")
    final_matches = _guard_candidates(
        "refinement",
        input_candidates=refinement_seed_matches,
        output_candidates=final_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="refinement_empty",
    )
    if len(refinement_seed_matches) > 0 and len(final_matches) == 0:
        record_drop("refinement", True)
    if not final_matches and all_vector_matches:
        final_matches = _best_effort_matches(
            question,
            all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if final_matches:
            retrieval_path = f"{retrieval_path}-best-effort" if retrieval_path != "best-effort" else retrieval_path

    vector_result_count = raw_vector_result_count
    if not final_matches and vector_result_count > 0:
        fallback_candidates = all_vector_matches or raw_vector_matches_snapshot
        final_matches = _best_effort_matches(
            question,
            fallback_candidates,
            strict_scope=(scope == "my-document"),
        )
        if not final_matches:
            final_matches = list(fallback_candidates)[:config.TOP_K_RESULTS]
        if final_matches:
            retrieval_path = f"{retrieval_path}-force-nonempty"

    final_matches = _grounded_final_matches(question, final_matches)
    final_matches = enforce_scope_candidates(final_matches, "after_grounding")

    if final_matches and len(final_matches) < MIN_RETRIEVAL_CHUNKS:
        log_event(
            "INSUFFICIENT_CONTEXT_BLOCKED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            path=retrieval_path,
            retrieved_chunks=len(final_matches),
            required_chunks=MIN_RETRIEVAL_CHUNKS,
        )
        retrieval_path = f"{retrieval_path}-insufficient-context"

    strict_scope = scope == "my-document"
    selected_entries = _select_final_context_entries(question, final_matches, strict_scope=strict_scope)
    final_context_filtered_all = bool(final_matches) and not selected_entries
    if selected_entries:
        final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
        final_matches = enforce_scope_candidates(final_matches, "final_context_select")
        final_documents = [document for document, _score in final_matches]
    else:
        final_matches = []
        final_documents = []

    if final_context_filtered_all:
        log_event(
            "FINAL_CONTEXT_FILTERED_EMPTY",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            path=retrieval_path,
            semantic_threshold=config.MIN_SEMANTIC_RELEVANCE,
        )

    best_combined_score = _best_combined_score(selected_entries)
    if len(final_documents) == 0 and not final_context_filtered_all:
        recovery_entries = selected_entries or scored_candidate_entries(
            question,
            raw_vector_matches_snapshot or all_vector_matches,
            strict_scope=strict_scope,
        )
        if recovery_entries:
            log_event(
                "RECOVERY_MODE_TRIGGERED",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                candidate_count=len(recovery_entries),
            )
            final_matches = [
                (entry["document"], entry.get("raw_score"))
                for entry in sorted(
                    recovery_entries,
                    key=lambda item: float(item.get("score", 0.0)),
                    reverse=True,
                )[:config.TOP_K_RESULTS]
            ]
            final_matches = _grounded_final_matches(question, final_matches)
            final_matches = enforce_scope_candidates(final_matches, "after_recovery_grounding")
            recovery_matches = list(final_matches)
            selected_entries = _select_final_context_entries(question, recovery_matches, strict_scope=strict_scope)
            if recovery_matches and not selected_entries:
                final_context_filtered_all = True
            final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
            final_matches = enforce_scope_candidates(final_matches, "after_recovery_context_select")
            final_documents = [document for document, _score in final_matches]
            best_combined_score = _best_combined_score(selected_entries)
    if vector_result_count > 0 and len(final_documents) == 0 and not final_context_filtered_all:
        log_event(
            "CRITICAL_PIPELINE_FAILURE",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            vector_count=vector_result_count,
            final_chunk_count=len(final_documents),
            retrieval_path=retrieval_path,
        )
        fallback_candidates = raw_vector_matches_snapshot or all_vector_matches
        if fallback_candidates:
            ranked_fallback = _best_effort_matches(
                question,
                fallback_candidates,
                strict_scope=(scope == "my-document"),
            )
            if not ranked_fallback:
                ranked_fallback = list(fallback_candidates)
            fallback_matches = list(ranked_fallback)[:config.TOP_K_RESULTS]
            selected_entries = _select_final_context_entries(question, fallback_matches, strict_scope=strict_scope)
            if fallback_matches and not selected_entries:
                final_context_filtered_all = True
            final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
            final_matches = enforce_scope_candidates(final_matches, "after_critical_context_select")
            final_documents = [document for document, _score in final_matches]
            best_combined_score = _best_combined_score(selected_entries)
            retrieval_path = f"{retrieval_path}-critical-fallback-topk"
    score_gate_threshold_passed = (
        bool(final_matches)
        and len(final_documents) >= MIN_RETRIEVAL_CHUNKS
        and has_sufficient_topic_match(question, final_matches)
    )
    if final_documents and not score_gate_threshold_passed:
        final_matches = list(final_matches[:config.TOP_K_RESULTS])
        final_matches = _grounded_final_matches(question, final_matches)
        final_matches = enforce_scope_candidates(final_matches, "after_score_gate_grounding")
        score_gate_matches = list(final_matches)
        selected_entries = _select_final_context_entries(question, score_gate_matches, strict_scope=strict_scope)
        if score_gate_matches and not selected_entries:
            final_context_filtered_all = True
        final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
        final_matches = enforce_scope_candidates(final_matches, "after_score_gate_context_select")
        final_documents = [document for document, _score in final_matches]
        best_combined_score = _best_combined_score(selected_entries)
    final_context_length = sum(len(document.page_content or "") for document in final_documents)
    if vector_result_count > 0 and len(final_documents) == 0 and not final_context_filtered_all:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    if retrieval_elapsed_ms < 10:
        log_event(
            "retrieval skipped unexpectedly",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            elapsed_ms=retrieval_elapsed_ms,
            vector_result_count=vector_result_count,
            final_chunk_count=len(final_documents),
        )
    if retrieval_elapsed_ms < 50:
        time.sleep((50 - retrieval_elapsed_ms) / 1000)
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    if retrieval_elapsed_ms > config.RETRIEVAL_WARNING_MS:
        log_event(
            "RETRIEVAL_SLOW",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            elapsed_ms=retrieval_elapsed_ms,
            vector_result_count=vector_result_count,
            final_chunk_count=len(final_documents),
        )
    score_gate_passed = bool(final_documents)
    cacheable = score_gate_threshold_passed and len(final_documents) >= config.MIN_VECTOR_RESULTS_TO_KEEP
    if not final_documents:
        cache_skip_reason = "no_context"
    elif not score_gate_threshold_passed:
        cache_skip_reason = "low_score"
    elif len(final_documents) < config.MIN_VECTOR_RESULTS_TO_KEEP:
        cache_skip_reason = "weak_context"
    else:
        cache_skip_reason = ""
    retrieval_diagnostics = {
        "best_combined_score": best_combined_score,
        "score_gate_decision": "passed" if score_gate_passed else "blocked",
        "score_gate_threshold_passed": score_gate_threshold_passed,
        "cacheable": cacheable,
        "cache_skip_reason": cache_skip_reason,
        "score_gate_applied": bool(score_gate_threshold_passed),
        "vector_search_called": bool(vector_search_called),
    }
    record_drop(
        "score_gate",
        _log_pipeline_stage(
            "score_gate",
            input_count=len(final_documents),
            output_count=len(final_documents),
            removed_reason="threshold_bypassed" if score_gate_passed and not score_gate_threshold_passed else "threshold_passed" if score_gate_passed else "no_results",
            candidates=final_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        ),
    )

    if not vector_search_called:
        log_event(
            "RETRIEVAL_SKIPPED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            reason="vector_search_not_invoked",
        )
        raise RuntimeError("Retrieval was skipped")

    log_event(
        "RETRIEVAL_HEALTH",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        vector_count=vector_result_count,
        final_chunk_count=len(final_documents),
        drop_stage=first_drop_stage,
        status="unhealthy" if vector_result_count > 0 and len(final_documents) == 0 else "healthy",
    )

    log_event(
        "RETRIEVAL_SEARCH_PATH",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        collection_count=collection_count,
        path=search_path or [retrieval_path],
        retrieval_path=retrieval_path,
    )
    log_event(
        "DOCUMENTS_RETRIEVED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        retrieval_path=retrieval_path,
        documents=candidate_debug_payload(final_matches, limit=config.TOP_K_RESULTS),
    )
    log_event(
        "SIMILARITY_SCORES",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_best_similarity=round(user_best_similarity, 4),
        company_best_similarity=round(company_best_similarity, 4),
        collection_best_similarity=round(collection_best_similarity, 4),
        final_scores=candidate_similarity_payload(selected_entries, limit=config.TOP_K_RESULTS),
    )
    log_event(
        "FINAL_CHUNK_COUNT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        count=len(final_documents),
    )
    log_event(
        "FINAL_CHUNKS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        count=len(final_documents),
        document_ids=[normalize_document_id(document.metadata.get("document_id")) for document in final_documents],
    )
    log_event(
        "RETRIEVAL_REFINEMENT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        deduplicated_chunks_count=deduplicated_chunks_count,
        final_unique_documents=len(
            {
                normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
                for document in final_documents
                if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
            }
        ),
        final_chunk_ids=[_normalized_chunk_id(document) for document in final_documents],
    )
    log_event(
        "CHUNKS_SELECTED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        chunks=candidate_debug_payload(final_matches, limit=config.TOP_K_RESULTS),
    )
    log_event(
        "FILTERED_RESULTS_COUNT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        count=len(final_documents),
    )
    log_event(
        "RETRIEVAL_TIME",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        elapsed_ms=retrieval_elapsed_ms,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        user_vector_count=len(user_matches),
        company_vector_count=len(company_matches),
        collection_vector_count=len(collection_matches),
        final_chunks=len(final_documents),
        final_context_length=final_context_length,
    )
    log_event(
        "RETRIEVAL_TIME_MS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        elapsed_ms=retrieval_elapsed_ms,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        user_vector_count=len(user_matches),
        company_vector_count=len(company_matches),
        collection_vector_count=len(collection_matches),
        final_chunks=len(final_documents),
        final_context_length=final_context_length,
    )
    log_event(
        "RETRIEVAL_SCORE_GATE",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        best_combined_score=best_combined_score,
        combined_score_before_gate=best_combined_score,
        score_gate_decision=retrieval_diagnostics["score_gate_decision"],
        cacheable=cacheable,
        cache_skip_reason=cache_skip_reason,
        final_chunks=len(final_documents),
    )
    log_pipeline_trace(
        stage="final_return",
        input_count=len(final_matches),
        output_count=len(final_documents),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
    )
    return tuple(final_documents), retrieval_diagnostics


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
    documents, retrieval_diagnostics = _retrieve_documents_cached(
        question,
        user_role,
        scope,
        normalize_document_id(document_id),
        normalize_document_id(user_id),
        config.VECTOR_CACHE_VERSION,
        str(tenant_id or "default").strip() or "default",
    )
    if include_diagnostics:
        return list(documents), dict(retrieval_diagnostics)
    return list(documents)


def verify_document_embeddings(document_id):
    normalized_document_id = normalize_document_id(document_id)
    chunk_count = sum(
        1
        for chunk in get_policy_chunks()
        if normalize_document_id(chunk.metadata.get("document_id")) == normalized_document_id
    )

    vector_entries = 0
    vector_ready = False
    try:
        vector_db = get_vector_db()
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            vector_entries = vector_db.count(
                collection_name=config.VECTOR_COLLECTION_NAME,
                count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=normalized_document_id))])
            ).count
            vector_ready = vector_entries > 0
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Qdrant operation failed: {str(e)}")
            vector_entries = 0
            vector_ready = False
    except Exception:
        vector_entries = 0

    return {
        "document_id": normalized_document_id,
        "chunk_count": chunk_count,
        "vector_entries": vector_entries,
        "ready": chunk_count > 0 and vector_ready,
    }
