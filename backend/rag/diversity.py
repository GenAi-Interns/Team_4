from __future__ import annotations

from . import config
from .normalization import (
    candidate_sort_key,
    document_page_key,
    document_section_key,
    document_text,
    document_text_hash,
    normalize_document_id,
)
from .logging_utils import log_event

try:  # pragma: no cover - optional vector dependency path
    from .vector_adapter import text_similarity as _embedding_text_similarity
except Exception:  # pragma: no cover - optional vector dependency path
    _embedding_text_similarity = None


def _safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _has_page_identity(page_key: tuple[str, object]) -> bool:
    return bool(page_key[0]) and page_key[1] is not None


def _document_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return normalize_document_id(metadata.get("document_id"))


def _token_similarity(left_text: str, right_text: str) -> float:
    left_tokens = set(str(left_text or "").lower().split())
    right_tokens = set(str(right_text or "").lower().split())
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    if union <= 0:
        return 0.0
    return max(0.0, min(1.0, intersection / union))


_POLICY_REPEAT_TERMS = {
    "carry",
    "entitlement",
    "entitlements",
    "forward",
    "health",
    "illness",
    "leave",
    "medical",
    "policy",
    "sick",
    "unwell",
    "unused",
}


def _semantic_page_duplicate(left_text: str, right_text: str) -> bool:
    left_tokens = set(str(left_text or "").lower().split())
    right_tokens = set(str(right_text or "").lower().split())
    if not left_tokens or not right_tokens:
        return False

    policy_overlap = (left_tokens & right_tokens) & _POLICY_REPEAT_TERMS
    token_overlap = _token_similarity(left_text, right_text)
    if len(policy_overlap) >= 4 and token_overlap >= 0.48:
        return True
    if {"leave", "entitlement"} <= policy_overlap and token_overlap >= 0.42:
        return True
    if {"leave", "sick"} <= policy_overlap and token_overlap >= 0.42:
        return True
    if {"carry", "forward", "leave"} <= policy_overlap and token_overlap >= 0.42:
        return True

    left_lead = tuple(str(left_text or "").lower().split()[:14])
    right_lead = tuple(str(right_text or "").lower().split()[:14])
    return bool(left_lead and left_lead == right_lead and len(policy_overlap) >= 2)


def text_similarity(left_text: str, right_text: str) -> float:
    if _embedding_text_similarity is not None:
        return _embedding_text_similarity(left_text, right_text)
    return _token_similarity(left_text, right_text)


def collapse_items(
    items,
    *,
    document_getter,
    score_getter,
    similarity_threshold: float = config.NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
):
    ranked_items = sorted(
        list(items or []),
        key=lambda item: (
            -_safe_float(score_getter(item)),
            candidate_sort_key(document_getter(item)),
        ),
    )
    kept_items = []
    kept_documents = []
    seen_pages = set()
    seen_text_hashes = set()
    removed_count = 0
    removed_page_duplicates = 0
    removed_near_duplicates = 0

    for item in ranked_items:
        document = document_getter(item)
        if document is None:
            continue
        text = document_text(document)
        if not text:
            removed_count += 1
            removed_near_duplicates += 1
            continue

        page_key = document_page_key(document)
        document_id = _document_id(document)
        text_hash = document_text_hash(document)
        text_hash_key = (document_id, text_hash)
        if text_hash and text_hash_key in seen_text_hashes:
            removed_count += 1
            removed_near_duplicates += 1
            continue

        if _has_page_identity(page_key):
            if page_key in seen_pages:
                removed_count += 1
                removed_page_duplicates += 1
                continue

        duplicate_found = False
        for kept_document in kept_documents:
            if document_id != _document_id(kept_document):
                continue
            kept_text = document_text(kept_document)
            if (
                text_similarity(text, kept_text) >= similarity_threshold
                or _semantic_page_duplicate(text, kept_text)
            ):
                duplicate_found = True
                break
        if duplicate_found:
            removed_count += 1
            removed_near_duplicates += 1
            continue

        kept_items.append(item)
        kept_documents.append(document)
        if _has_page_identity(page_key):
            seen_pages.add(page_key)
        if text_hash:
            seen_text_hashes.add(text_hash_key)

    dedupe_info = {
        "input_count": len(ranked_items),
        "output_count": len(kept_items),
        "removed_count": removed_count,
        "removed_page_duplicates": removed_page_duplicates,
        "removed_near_duplicates": removed_near_duplicates,
        "deduplicated": bool(removed_count > 0),
    }
    if removed_page_duplicates:
        log_event(
            "PAGE_DEDUP_APPLIED",
            input_count=len(ranked_items),
            output_count=len(kept_items),
            removed_count=removed_page_duplicates,
            drop_reason="duplicate_document_page",
        )
    if removed_near_duplicates:
        log_event(
            "SEMANTIC_DEDUP_APPLIED",
            input_count=len(ranked_items),
            output_count=len(kept_items),
            removed_count=removed_near_duplicates,
            similarity_threshold=similarity_threshold,
            drop_reason="near_duplicate_text",
        )
    return kept_items, dedupe_info


def limit_items_per_document(
    items,
    *,
    document_getter,
    score_getter,
    max_chunks_per_document: int | None = None,
):
    limit = max(1, int(max_chunks_per_document or config.MAX_FINAL_CHUNKS_PER_DOCUMENT))
    ranked_items = sorted(
        list(items or []),
        key=lambda item: (
            -_safe_float(score_getter(item)),
            candidate_sort_key(document_getter(item)),
        ),
    )
    kept_items = []
    per_document_counts: dict[str, int] = {}

    for item in ranked_items:
        document = document_getter(item)
        if document is None:
            continue
        document_id = _document_id(document) or f"__missing__:{len(per_document_counts)}"
        count = per_document_counts.get(document_id, 0)
        if count >= limit:
            continue
        kept_items.append(item)
        per_document_counts[document_id] = count + 1

    if len(kept_items) != len(ranked_items):
        log_event(
            "DOCUMENT_DIVERSITY_APPLIED",
            max_chunks_per_document=limit,
            before_count=len(ranked_items),
            after_count=len(kept_items),
        )
    return kept_items


def select_diverse_items(
    items,
    *,
    document_getter,
    relevance_getter,
    max_results: int,
    min_results: int = 1,
):
    ranked_items = sorted(
        list(items or []),
        key=lambda item: (
            -_safe_float(relevance_getter(item)),
            candidate_sort_key(document_getter(item)),
        ),
    )
    if not ranked_items:
        return []
    if len(ranked_items) <= max_results:
        return ranked_items[:max_results]

    selected_items = []
    same_doc_penalty_count = 0
    skipped_same_doc_limit = 0
    while ranked_items and len(selected_items) < max_results:
        best_index = None
        best_mmr_score = float("-inf")
        best_diversity_score = 0.0

        for index, item in enumerate(ranked_items):
            document = document_getter(item)
            relevance = max(0.0, min(1.0, _safe_float(relevance_getter(item))))
            if document is None:
                continue

            document_id = _document_id(document)
            same_document_count = sum(
                1
                for selected_item in selected_items
                if _document_id(document_getter(selected_item)) == document_id and document_id
            )
            selected_document_ids = {
                _document_id(document_getter(selected_item))
                for selected_item in selected_items
                if _document_id(document_getter(selected_item))
            }
            remaining_document_ids = {
                _document_id(document_getter(remaining_item))
                for remaining_item in ranked_items
                if _document_id(document_getter(remaining_item))
            }
            has_alternative_document = bool(remaining_document_ids - selected_document_ids - {document_id})
            if same_document_count >= 2 and has_alternative_document and relevance < 0.92:
                skipped_same_doc_limit += 1
                continue
            diversity_multiplier = 0.82 ** same_document_count if same_document_count else 1.0
            adjusted_relevance = relevance * diversity_multiplier

            if not selected_items:
                diversity_score = 1.0
                mmr_score = adjusted_relevance
            else:
                page_key = document_page_key(document)
                section_key = document_section_key(document)
                normalized_text = document_text(document)

                max_similarity = 0.0
                same_document_penalty = 0.0
                same_page_penalty = 0.0
                same_section_penalty = 0.0
                seen_document = False
                seen_page = False
                seen_section = False

                for selected_item in selected_items:
                    selected_document = document_getter(selected_item)
                    if selected_document is None:
                        continue
                    max_similarity = max(
                        max_similarity,
                        text_similarity(normalized_text, document_text(selected_document)),
                    )
                    if _document_id(selected_document) == document_id and document_id:
                        seen_document = True
                        same_document_penalty = max(same_document_penalty, 0.08)
                    if document_page_key(selected_document) == page_key and _has_page_identity(page_key):
                        seen_page = True
                        same_page_penalty = max(same_page_penalty, 0.18)
                    if document_section_key(selected_document) == section_key and section_key[2]:
                        seen_section = True
                        same_section_penalty = max(same_section_penalty, 0.10)

                diversity_bonus = 0.0
                if not seen_document:
                    diversity_bonus += 0.18
                if not seen_page:
                    diversity_bonus += 0.16
                if not seen_section:
                    diversity_bonus += 0.10

                diversity_score = max(
                    0.0,
                    min(
                        1.0,
                        (1.0 - max_similarity)
                        + diversity_bonus
                        - same_document_penalty
                        - same_page_penalty
                        - same_section_penalty,
                    ),
                )
                mmr_score = (
                    (config.DIVERSITY_MMR_LAMBDA * adjusted_relevance)
                    + ((1.0 - config.DIVERSITY_MMR_LAMBDA) * diversity_score)
                    - same_document_penalty
                    - same_page_penalty
                )

            if mmr_score > best_mmr_score:
                best_index = index
                best_mmr_score = mmr_score
                best_diversity_score = diversity_score

        if best_index is None:
            break

        selected_item = ranked_items.pop(best_index)
        selected_document = document_getter(selected_item)
        selected_document_id = _document_id(selected_document)
        previous_document_count = sum(
            1
            for existing_item in selected_items
            if _document_id(document_getter(existing_item)) == selected_document_id and selected_document_id
        )
        diversity_multiplier = 0.82 ** previous_document_count if previous_document_count else 1.0
        if previous_document_count:
            same_doc_penalty_count += 1
        selected_items.append(selected_item)
        if isinstance(selected_item, dict):
            selected_item["diversity_score"] = round(best_diversity_score, 4)
            selected_item["mmr_score"] = round(best_mmr_score, 4)
            selected_item["diversity_multiplier"] = round(float(diversity_multiplier), 4)
            if diversity_multiplier < 1.0:
                for score_key in ("final_score", "selection_score", "combined_relevance", "score", "similarity"):
                    if selected_item.get(score_key) is not None:
                        selected_item[score_key] = max(0.0, min(1.0, _safe_float(selected_item[score_key]) * diversity_multiplier))
                metadata = getattr(selected_item.get("document"), "metadata", {}) or {}
                if isinstance(metadata, dict):
                    metadata["diversity_multiplier"] = round(float(diversity_multiplier), 4)
                    if selected_item.get("final_score") is not None:
                        metadata["final_score"] = selected_item["final_score"]
                    if selected_item.get("score") is not None:
                        metadata["score"] = selected_item["score"]

    selected_doc_ids = {
        _document_id(document_getter(item))
        for item in selected_items
        if _document_id(document_getter(item))
    }
    log_event(
        "MMR_DIVERSITY_METRICS",
        input_count=len(list(items or [])),
        output_count=len(selected_items),
        document_diversity_ratio=round(float(len(selected_doc_ids) / max(1, len(selected_items))), 4),
        same_doc_penalty_count=int(same_doc_penalty_count),
        skipped_same_doc_limit=int(skipped_same_doc_limit),
    )

    if len(selected_items) >= min_results:
        return selected_items

    remaining_items = [
        item
        for item in ranked_items
        if item not in selected_items
    ]
    selected_items.extend(remaining_items[: max(0, min_results - len(selected_items))])
    return selected_items[:max_results]
