from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from functools import lru_cache
from hashlib import sha1
from pathlib import Path
from threading import RLock

from . import config
from .diversity import collapse_items, limit_items_per_document
from .logging_utils import log_event
from .normalization import cached_normalize_text, candidate_sort_key, document_text_hash, normalize_document_id
from .query_processing import build_query_profile, intent_fusion_score

logger = logging.getLogger(__name__)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
LOCAL_RERANKER_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "reranker"
REQUIRED_LOCAL_RERANKER_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "modules.json",
    "sentence_bert_config.json",
)


@lru_cache(maxsize=1)
def _cross_encoder_class():
    try:  # pragma: no cover - optional dependency path
        from sentence_transformers import CrossEncoder as cross_encoder_class

        return cross_encoder_class
    except Exception:  # pragma: no cover - optional dependency path
        return None


def _clamp_score(value: float) -> float:
    try:
        numeric = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        log_event("INVALID_SCORE_SANITIZED", field="score", raw_value=str(value)[:80], sanitized_value=0.0)
        numeric = 0.0
    if not math.isfinite(numeric):
        log_event("INVALID_SCORE_SANITIZED", field="score", raw_value=str(value)[:80], sanitized_value=0.0)
        numeric = 0.0
    return max(0.0, min(1.0, numeric))


def rerank_question_key(question: str) -> str:
    normalized_question = cached_normalize_text(question)
    if not normalized_question:
        return ""
    return sha1(normalized_question.encode("utf-8")).hexdigest()[:16]


def _optional_score(value):
    try:
        if value is None:
            return None
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    except (TypeError, ValueError):
        return None


def _first_score(entry, keys, *, default: float = 0.0) -> float:
    for key in keys:
        value = _optional_score(entry.get(key))
        if value is not None:
            return _clamp_score(value)
    return _clamp_score(default)


def _normalize_cross_encoder_scores(values) -> list[float]:
    numeric_values = [float(value) for value in values]
    if not numeric_values:
        return []
    if any(value < 0.0 or value > 1.0 for value in numeric_values):
        return [_clamp_score(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, value))))) for value in numeric_values]
    return [_clamp_score(value) for value in numeric_values]


_GENERIC_SECTION_TERMS = ("purpose", "scope", "introduction")
_SHORT_TERM_ALLOWLIST = {"hr", "it"}
_KEYWORD_INTENT_TERMS = {
    "responsibilities",
    "responsibility",
    "roles",
    "role",
    "policy",
}


def _document_metadata(document) -> dict:
    return getattr(document, "metadata", {}) or {}


def _document_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()


def _semantic_similarity(question: str, text: str) -> float:
    from .vector_adapter import semantic_similarity

    return semantic_similarity(question, text)


def _normalized_text(value: str) -> str:
    return " ".join(str(value or "").lower().split()).strip()


def _query_keywords(profile) -> tuple[str, ...]:
    prioritized_groups = (
        profile.get("specific_focus_terms") or (),
        profile.get("original_focus_terms") or (),
        profile.get("grounding_query_terms") or (),
        profile.get("query_terms") or (),
    )
    keywords = []
    seen_keywords = set()

    for group in prioritized_groups:
        for term in group:
            normalized_term = _normalized_text(term)
            if not normalized_term:
                continue
            if normalized_term in config.QUERY_STOPWORDS or normalized_term in config.GENERIC_RELEVANCE_TERMS:
                continue
            if len(normalized_term) <= 2 and normalized_term not in _SHORT_TERM_ALLOWLIST:
                continue
            if normalized_term in seen_keywords:
                continue
            seen_keywords.add(normalized_term)
            keywords.append(normalized_term)

    return tuple(keywords[:8])


def _keyword_intent_multiplier(profile=None) -> float:
    profile = profile or {}
    normalized_question = _normalized_text(profile.get("normalized_question") or "")
    query_terms = {
        _normalized_text(term)
        for term in (
            profile.get("specific_focus_terms")
            or profile.get("original_focus_terms")
            or profile.get("query_terms")
            or ()
        )
    }
    if any(term in query_terms for term in _KEYWORD_INTENT_TERMS):
        return 1.35
    if any(term in normalized_question for term in _KEYWORD_INTENT_TERMS):
        return 1.25
    if profile.get("is_policy_query"):
        return 1.1
    return 1.0


def _keyword_match(term: str, normalized_text: str, text_tokens: tuple[str, ...]) -> bool:
    if not term or not normalized_text:
        return False

    if " " in term:
        return term in normalized_text

    if re.search(rf"\b{re.escape(term)}\b", normalized_text) is not None:
        return True

    if len(term) >= 6:
        prefix = term[:5]
        return any(token.startswith(prefix) for token in text_tokens if len(token) >= 5)

    return False


def _matched_keywords(document, keywords) -> tuple[str, ...]:
    normalized_text = _normalized_text(
        " ".join(
            filter(
                None,
                (
                    str(_document_metadata(document).get("section_title") or "").strip(),
                    str(_document_metadata(document).get("section") or "").strip(),
                    str(_document_metadata(document).get("heading") or "").strip(),
                    _document_text(document),
                ),
            )
        )
    )
    if not normalized_text:
        return ()

    text_tokens = tuple(re.findall(r"[a-z0-9]+", normalized_text))
    return tuple(term for term in keywords if _keyword_match(term, normalized_text, text_tokens))


def _rerank_question_text(question: str, profile) -> str:
    hybrid_query = (profile or {}).get("hybrid_query") or {}
    if not hybrid_query:
        return question
    phrases = ", ".join(list(hybrid_query.get("phrases") or ())[:6])
    domains = ", ".join(list(hybrid_query.get("domains") or ())[:6])
    keywords = ", ".join(list(hybrid_query.get("keywords") or ())[:8])
    focus_parts = [
        f"keywords: {keywords}" if keywords else "",
        f"phrases: {phrases}" if phrases else "",
        f"domains: {domains}" if domains else "",
    ]
    focus_text = "; ".join(part for part in focus_parts if part)
    return f"{question}\nRerank focus: {focus_text}" if focus_text else question


def entry_keyword_boost(entry, profile=None, *, keywords=None) -> float:
    if not profile:
        return 0.0

    document = entry["document"]
    matched_terms = _matched_keywords(document, keywords or _query_keywords(profile))
    hit_count = len(matched_terms)
    if hit_count <= 0:
        return 0.0
    if hit_count == 1:
        base_boost = 0.03
    elif hit_count == 2:
        base_boost = 0.05
    elif hit_count == 3:
        base_boost = 0.07
    else:
        base_boost = 0.08
    return min(0.12, base_boost * _keyword_intent_multiplier(profile))


def entry_section_penalty(entry, profile=None) -> float:
    profile = profile or {}
    normalized_question = _normalized_text(profile.get("normalized_question") or "")
    ignored_terms = set()
    if profile.get("asks_objective") or profile.get("asks_reason"):
        ignored_terms.add("purpose")
        ignored_terms.add("introduction")
    if profile.get("asks_applicability"):
        ignored_terms.add("scope")
    if "introduction" in normalized_question or "overview" in normalized_question:
        ignored_terms.add("introduction")

    metadata = _document_metadata(entry["document"])
    heading_text = _normalized_text(
        " ".join(
            filter(
                None,
                (
                    str(metadata.get("section_title") or "").strip(),
                    str(metadata.get("section") or "").strip(),
                    str(metadata.get("heading") or "").strip(),
                ),
            )
        )
    )
    content_lead = _normalized_text(_document_text(entry["document"])[:180])

    heading_hits = {
        term
        for term in _GENERIC_SECTION_TERMS
        if term not in ignored_terms and re.search(rf"\b{re.escape(term)}\b", heading_text)
    }
    if heading_hits:
        return min(0.06, 0.04 + (0.01 * max(0, len(heading_hits) - 1)))

    lead_hits = {
        term
        for term in _GENERIC_SECTION_TERMS
        if term not in ignored_terms and re.search(rf"\b{re.escape(term)}\b", content_lead)
    }
    if lead_hits:
        return min(0.05, 0.03 + (0.01 * max(0, len(lead_hits) - 1)))

    return 0.0


def _entry_base_score(entry) -> float:
    return _first_score(
        entry,
        (
            "raw_retrieval_score",
            "raw_hybrid_score",
            "raw_score",
            "retrieval_score",
            "normalized_score",
            "combined_relevance",
            "hybrid_score",
            "similarity",
            "score",
        ),
    )


def _fallback_rank_score(entry) -> float:
    vector_similarity = _clamp_score(float(entry.get("vector_similarity", 0.0) or 0.0))
    keyword_score = _clamp_score(float(entry.get("keyword_score", 0.0) or 0.0))
    bm25_score = _clamp_score(float(entry.get("normalized_bm25_score", entry.get("bm25_score", 0.0)) or 0.0))
    semantic_score = _clamp_score(float(entry.get("semantic_fallback_score", 0.0) or 0.0))
    semantic_overlap = max(
        semantic_score,
        _clamp_score(float(entry.get("semantic_overlap_score", 0.0) or 0.0)),
        keyword_score,
    )
    return _clamp_score(
        (0.45 * vector_similarity)
        + (0.35 * bm25_score)
        + (0.20 * semantic_overlap)
    )


def _entry_dedupe_key(entry) -> tuple[str, object, str]:
    metadata = _document_metadata(entry["document"])
    document_id = normalize_document_id(metadata.get("document_id"))
    page = metadata.get("page")
    content_hash = document_text_hash(entry["document"])[:24]
    return (document_id, page, content_hash)


def _dedupe_entries(entries):
    deduped_entries, dedupe_info = collapse_items(
        entries,
        document_getter=lambda entry: entry["document"],
        score_getter=_entry_base_score,
    )
    return list(deduped_entries), dedupe_info


def _page_key(entry) -> tuple[str, object]:
    metadata = _document_metadata(entry["document"])
    return (normalize_document_id(metadata.get("document_id")), metadata.get("page"))


def _dedupe_page_entries(entries):
    selected = {}
    for entry in entries or []:
        key = _page_key(entry)
        if not key[0] or key[1] is None:
            selected[(key[0], key[1], document_text_hash(entry["document"])[:24])] = entry
            continue
        current = selected.get(key)
        if current is None or _entry_base_score(entry) > _entry_base_score(current):
            selected[key] = entry
    return list(selected.values())


def _score_distribution_metrics(entries) -> dict[str, object]:
    entry_list = list(entries or [])
    scores = [
        _first_score(entry, ("final_score", "selection_score", "rerank_score", "retrieval_score", "normalized_score"))
        for entry in entry_list
    ]
    if not scores:
        return {
            "score_std_dev": 0.0,
            "score_entropy": 0.0,
            "document_diversity_ratio": 0.0,
            "vector_weight_ratio": 0.0,
            "bm25_weight_ratio": 0.0,
        }
    mean_score = sum(scores) / len(scores)
    variance = sum((score - mean_score) ** 2 for score in scores) / len(scores)
    positive_total = sum(max(0.0, score) for score in scores)
    if positive_total > 0.0:
        entropy = -sum(
            (score / positive_total) * math.log(max(score / positive_total, 1e-12), 2)
            for score in scores
            if score > 0.0
        )
        entropy = entropy / max(1.0, math.log(len(scores), 2)) if len(scores) > 1 else 0.0
    else:
        entropy = 0.0
    document_ids = {
        normalize_document_id(_document_metadata(entry["document"]).get("document_id"))
        for entry in entry_list
        if normalize_document_id(_document_metadata(entry["document"]).get("document_id"))
    }
    vector_total = sum(float(entry.get("vector_similarity", 0.0) or 0.0) for entry in entry_list)
    bm25_total = sum(float(entry.get("normalized_bm25_score", entry.get("bm25_score", 0.0)) or 0.0) for entry in entry_list)
    signal_total = vector_total + bm25_total
    return {
        "score_std_dev": round(math.sqrt(variance), 4),
        "score_entropy": round(float(entropy), 4),
        "document_diversity_ratio": round(float(len(document_ids) / max(1, len(entry_list))), 4),
        "vector_weight_ratio": round(float(vector_total / signal_total), 4) if signal_total > 0.0 else 0.0,
        "bm25_weight_ratio": round(float(bm25_total / signal_total), 4) if signal_total > 0.0 else 0.0,
    }


def _entry_log_payload(entries, *, limit: int = 5) -> list[dict[str, object]]:
    payload = []
    seen_document_ids = set()
    for entry in list(entries or []):
        metadata = _document_metadata(entry["document"])
        document_id = normalize_document_id(metadata.get("document_id"))
        if document_id and document_id in seen_document_ids:
            continue
        if document_id:
            seen_document_ids.add(document_id)
        payload.append(
            {
                "document_id": document_id,
                "page": metadata.get("page"),
                "chunk_id": str(metadata.get("chunk_id") or metadata.get("section_id") or metadata.get("id") or "").strip(),
                "score": round(float(entry.get("final_score", entry.get("selection_score", entry.get("rerank_score", 0.0))) or 0.0), 4),
                "cross_encoder_score": (
                    round(float(entry["cross_encoder_score"]), 4)
                    if entry.get("cross_encoder_score") is not None
                    else None
                ),
                "fallback_rerank_score": round(float(entry.get("fallback_rerank_score", 0.0) or 0.0), 4),
                "deduplicated": bool(entry.get("deduplicated", False)),
                "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
            }
        )
        if len(payload) >= limit:
            break
    return payload


def _entry_ranking_key(entry):
    return (
        -_first_score(entry, ("final_score", "selection_score", "rerank_score", "fallback_rerank_score", "hybrid_score", "combined_relevance", "similarity")),
        -float(entry.get("cross_encoder_score", 0.0) or 0.0),
        -float(entry.get("keyword_boost", 0.0) or 0.0),
        float(entry.get("section_penalty", 0.0) or 0.0),
        -float(entry.get("hybrid_score", entry.get("combined_relevance", entry.get("similarity", 0.0))) or 0.0),
        -float(entry.get("section_intent_boost", 0.0) or 0.0),
        -int(entry.get("exact_term_matches", 0) or 0),
        -float(entry.get("phrase_boost", 0.0) or 0.0),
        candidate_sort_key(entry["document"]),
    )


def post_retrieval_rank_entries(question: str, entries, *, model=None, profile=None):
    candidate_entries = list(entries or [])
    if not candidate_entries:
        return []

    profile = profile or build_query_profile(question)
    request_key = rerank_question_key(profile.get("normalized_question") or question)
    keywords = _query_keywords(profile)
    rerank_question = _rerank_question_text(question, profile)
    before_dedup_count = len(candidate_entries)
    candidate_entries, dedupe_info = _dedupe_entries(candidate_entries)
    after_dedup_count = len(candidate_entries)
    before_page_dedup_count = after_dedup_count
    candidate_entries = _dedupe_page_entries(candidate_entries)
    candidate_entries = limit_items_per_document(
        candidate_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=lambda entry: _entry_base_score(entry),
        max_chunks_per_document=config.MAX_FINAL_CHUNKS_PER_DOCUMENT,
    )
    log_event(
        "PAGE_DEDUP_APPLIED",
        question=str(question or "")[:200],
        before_count=before_page_dedup_count,
        after_count=len(candidate_entries),
        removed_count=max(0, before_page_dedup_count - len(candidate_entries)),
    )
    candidate_entries.sort(key=_entry_ranking_key)

    max_candidates = min(len(candidate_entries), config.MAX_RERANK_CANDIDATES, config.TOP_K_CANDIDATES, 10)
    rerank_candidates = list(candidate_entries[:max_candidates])
    cross_scores = {}
    rerank_applied = False
    reranker_failed = False

    if model is not None and rerank_candidates:
        try:  # pragma: no cover - depends on local model state
            pairs = [
                (
                    rerank_question,
                    _document_text(entry["document"]),
                )
                for entry in rerank_candidates
            ]
            predict_started = time.perf_counter()
            raw_scores = model.predict(
                pairs,
                show_progress_bar=False,
                batch_size=min(8, len(pairs)),
            )
            predict_elapsed_ms = (time.perf_counter() - predict_started) * 1000
            logger.info("[RERANKER] Scored %s chunks in %.0fms", len(pairs), predict_elapsed_ms)
            normalized_scores = _normalize_cross_encoder_scores(raw_scores)
            cross_scores = {
                _entry_dedupe_key(entry): normalized_scores[index]
                for index, entry in enumerate(rerank_candidates)
            }
            rerank_applied = bool(cross_scores)
        except Exception as exc:
            reranker_failed = True
            raise RuntimeError(f"Reranker failed to score candidates: {exc}") from exc

    reranked_entries = []
    for entry in candidate_entries:
        updated_entry = dict(entry)
        if "semantic_fallback_score" not in updated_entry:
            try:
                updated_entry["semantic_fallback_score"] = _semantic_similarity(
                    profile.get("embedding_query") or rerank_question,
                    _document_text(updated_entry["document"]),
                )
            except Exception:
                updated_entry["semantic_fallback_score"] = 0.0
        retrieval_score = _entry_base_score(updated_entry)
        fallback_base_score = _fallback_rank_score(updated_entry)
        if updated_entry.get("vector_similarity") is None and updated_entry.get("keyword_score") is None:
            fallback_base_score = max(fallback_base_score, retrieval_score)
        cross_score = cross_scores.get(_entry_dedupe_key(updated_entry))
        keyword_boost = entry_keyword_boost(updated_entry, profile=profile, keywords=keywords)
        fusion_intent_score = intent_fusion_score(profile, _document_text(updated_entry["document"]))
        intent_coverage_score = _clamp_score(float(updated_entry.get("intent_coverage_score", 0.0) or 0.0))
        document_diversity_score = _clamp_score(float(updated_entry.get("diversity_score", 0.0) or 0.0))
        final_document_score = _clamp_score(float(updated_entry.get("final_document_score", 0.0) or 0.0))
        section_penalty = entry_section_penalty(updated_entry, profile=profile)
        context_completeness = _clamp_score(float(updated_entry.get("context_completeness", 0.0) or 0.0))
        completeness_bonus = min(0.08, context_completeness * 0.08)
        cross_encoder_score = _clamp_score(cross_score) if cross_score is not None else None
        rerank_score = cross_encoder_score if cross_encoder_score is not None else fallback_base_score
        rerank_multiplier = (
            0.75 + (0.50 * cross_encoder_score)
            if cross_encoder_score is not None
            else 0.85 + (0.25 * fallback_base_score)
        )
        confidence_multiplier = (
            0.96
            + min(0.08, context_completeness * 0.08)
            + min(0.04, keyword_boost * 0.5)
            + min(0.04, fusion_intent_score * 0.04)
            - min(0.05, section_penalty)
        )
        diversity_multiplier = 1.0
        raw_final_score = retrieval_score * rerank_multiplier * diversity_multiplier * confidence_multiplier
        document_level_score = _clamp_score(
            (raw_final_score * 0.55)
            + (intent_coverage_score * 0.30)
            + (document_diversity_score * 0.15)
        )
        final_score = max(_clamp_score(raw_final_score), document_level_score, final_document_score)

        updated_entry["base_rank_score"] = fallback_base_score
        updated_entry["retrieval_score"] = retrieval_score
        updated_entry["original_base_score"] = retrieval_score
        updated_entry["keyword_boost"] = keyword_boost
        updated_entry["intent_fusion_score"] = fusion_intent_score
        updated_entry["intent_coverage_score"] = intent_coverage_score
        updated_entry["final_document_score"] = final_document_score
        updated_entry["section_penalty"] = section_penalty
        updated_entry["context_completeness"] = context_completeness
        updated_entry["completeness_bonus"] = completeness_bonus
        if cross_encoder_score is not None:
            updated_entry["cross_encoder_score"] = cross_encoder_score
        else:
            updated_entry.pop("cross_encoder_score", None)
        updated_entry["fallback_rerank_score"] = fallback_base_score
        updated_entry["rerank_multiplier"] = rerank_multiplier
        updated_entry["confidence_multiplier"] = confidence_multiplier
        updated_entry["diversity_multiplier"] = diversity_multiplier
        updated_entry["raw_final_score"] = raw_final_score
        updated_entry["final_score"] = final_score
        updated_entry["rerank_score"] = rerank_score
        updated_entry["selection_score"] = final_score
        updated_entry["combined_relevance"] = final_score
        updated_entry["similarity"] = final_score
        updated_entry["score"] = final_score
        updated_entry["rerank_applied"] = rerank_applied
        updated_entry["deduplicated"] = bool(updated_entry.get("deduplicated", False) or dedupe_info.get("deduplicated"))
        updated_entry["diversity_score"] = float(updated_entry.get("diversity_score", 0.0) or 0.0)
        updated_entry["rerank_stage_count"] = int(updated_entry.get("rerank_stage_count") or 0) + 1

        metadata = _document_metadata(updated_entry["document"])
        if isinstance(metadata, dict):
            metadata["score"] = final_score
            metadata["final_score"] = final_score
            metadata["raw_final_score"] = raw_final_score
            metadata["retrieval_score"] = retrieval_score
            metadata["rerank_score"] = rerank_score
            metadata["fallback_rerank_score"] = fallback_base_score
            if cross_encoder_score is not None:
                metadata["cross_encoder_score"] = cross_encoder_score
            else:
                metadata.pop("cross_encoder_score", None)
            metadata["semantic_fallback_score"] = updated_entry["semantic_fallback_score"]
            metadata["intent_fusion_score"] = round(float(fusion_intent_score), 4)
            metadata["intent_coverage_score"] = round(float(intent_coverage_score), 4)
            metadata["final_document_score"] = round(float(final_document_score), 4)
            metadata["deduplicated"] = updated_entry["deduplicated"]
            metadata["rerank_stage_count"] = updated_entry["rerank_stage_count"]
            metadata["rerank_question_key"] = request_key
        reranked_entries.append(updated_entry)

    rerank_applied = any(
        float(entry.get("cross_encoder_score") or 0.0) > 0.0
        for entry in reranked_entries
    )
    if not rerank_applied:
        assert all(
            float(entry.get("cross_encoder_score") or 0.0) == 0.0
            for entry in reranked_entries
        )
    reranked_entries.sort(key=_entry_ranking_key)
    per_document_counts = defaultdict(int)
    score_changes = []
    same_doc_penalty_count = 0
    for updated_entry in reranked_entries:
        metadata = _document_metadata(updated_entry["document"])
        document_id = normalize_document_id(metadata.get("document_id"))
        repeat_index = per_document_counts[document_id]
        diversity_multiplier = 0.82 ** repeat_index if repeat_index else 1.0
        if repeat_index:
            same_doc_penalty_count += 1
        updated_entry["document_repeat_penalty"] = round(float(1.0 - diversity_multiplier), 4)
        updated_entry["diversity_multiplier"] = round(float(diversity_multiplier), 4)
        updated_entry["final_score"] = _clamp_score(float(updated_entry.get("final_score", 0.0) or 0.0) * diversity_multiplier)
        updated_entry["selection_score"] = updated_entry["final_score"]
        updated_entry["combined_relevance"] = updated_entry["final_score"]
        updated_entry["score"] = updated_entry["final_score"]
        if isinstance(metadata, dict):
            metadata["document_repeat_penalty"] = updated_entry["document_repeat_penalty"]
            metadata["diversity_multiplier"] = updated_entry["diversity_multiplier"]
            metadata["final_score"] = updated_entry["final_score"]
            metadata["score"] = updated_entry["final_score"]
        score_changes.append(
            {
                "document_id": document_id,
                "page": metadata.get("page"),
                "before": round(float(updated_entry.get("original_base_score", 0.0) or 0.0), 4),
                "after": round(float(updated_entry.get("final_score", 0.0) or 0.0), 4),
                "cross_encoder_score": (
                    round(float(updated_entry["cross_encoder_score"]), 4)
                    if updated_entry.get("cross_encoder_score") is not None
                    else None
                ),
                "fallback_rerank_score": round(float(updated_entry.get("fallback_rerank_score", 0.0) or 0.0), 4),
                "keyword_boost": round(float(updated_entry.get("keyword_boost", 0.0) or 0.0), 4),
                "intent_fusion_score": round(float(updated_entry.get("intent_fusion_score", 0.0) or 0.0), 4),
                "completeness_bonus": round(float(updated_entry.get("completeness_bonus", 0.0) or 0.0), 4),
                "diversity_multiplier": round(float(diversity_multiplier), 4),
            }
        )
        per_document_counts[document_id] += 1

    reranked_entries.sort(key=_entry_ranking_key)
    for updated_entry in reranked_entries:
        updated_entry["rerank_applied"] = rerank_applied
        metadata = _document_metadata(updated_entry["document"])
        if isinstance(metadata, dict):
            metadata["rerank_applied"] = rerank_applied
            metadata["rerank_stage_count"] = max(1, int(metadata.get("rerank_stage_count") or 1))
            metadata["rerank_question_key"] = request_key
        updated_entry["rerank_stage_count"] = max(1, int(updated_entry.get("rerank_stage_count") or 1))
    metrics = _score_distribution_metrics(reranked_entries)
    log_event(
        "POST_RETRIEVAL_RERANKING",
        question=str(question or "")[:200],
        before_dedup_count=before_dedup_count,
        after_dedup_count=after_dedup_count,
        deduplicated=bool(dedupe_info.get("deduplicated")),
        removed_page_duplicates=int(dedupe_info.get("removed_page_duplicates", 0) or 0),
        removed_near_duplicates=int(dedupe_info.get("removed_near_duplicates", 0) or 0),
        rerank_applied=rerank_applied,
        rerank_stage_count=1,
        reranker_failed=reranker_failed,
        rerank_candidate_count=max_candidates,
        same_doc_penalty_count=int(same_doc_penalty_count),
        **metrics,
        keyword_terms=list(keywords),
        score_changes=score_changes[: min(5, len(score_changes))],
        reranked_docs=_entry_log_payload(reranked_entries, limit=min(config.TOP_K_RESULTS, 5)),
    )
    if metrics["score_std_dev"] < 0.03 and len(reranked_entries) >= 3:
        log_event(
            "RANKING_COLLAPSE_WARNING",
            question=str(question or "")[:200],
            stage="post_retrieval_reranking",
            score_std_dev=metrics["score_std_dev"],
            score_entropy=metrics["score_entropy"],
            candidate_count=len(reranked_entries),
        )
    if not rerank_applied:
        raise RuntimeError(
            "Reranker failed to apply cross-encoder scores."
            if reranker_failed or model is None
            else "Reranker returned no cross-encoder scores."
        )
    return reranked_entries


_MODEL_LOAD_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policygpt-reranker-loader")
_RERANKER_LOCK = RLock()
_RERANKER_MODEL = None
_reranker_instance = None
_RERANKER_LOAD_ATTEMPTED = False
_RERANKER_LOAD_FAILED = False


def _initial_reranker_status() -> dict[str, object]:
    return {
        "status": "pending",
        "model": config.RERANKER_MODEL_NAME,
        "model_name": config.RERANKER_MODEL_NAME,
        "local_model_path": config.RERANKER_LOCAL_MODEL_PATH,
        "allow_remote_downloads": bool(config.RERANKER_ALLOW_DOWNLOAD),
        "load_timeout_seconds": float(config.RERANKER_LOAD_TIMEOUT_SECONDS),
        "load_attempted": False,
        "load_failed": False,
        "model_loaded": False,
        "load_source": "",
        "fallback_active": False,
        "failure_reason": "",
        "reranker_loaded_local": False,
        "reranker_loaded_remote": False,
        "reranker_fallback_active": False,
        "reranker_load_failure_reason": "",
    }


_RERANKER_STATUS = _initial_reranker_status()


def _set_reranker_status(**updates) -> dict[str, object]:
    _RERANKER_STATUS.update(
        {
            "model": config.RERANKER_MODEL_NAME,
            "model_name": config.RERANKER_MODEL_NAME,
            "local_model_path": config.RERANKER_LOCAL_MODEL_PATH,
            "allow_remote_downloads": bool(config.RERANKER_ALLOW_DOWNLOAD),
            "load_timeout_seconds": float(config.RERANKER_LOAD_TIMEOUT_SECONDS),
        }
    )
    _RERANKER_STATUS.update(updates)
    return dict(_RERANKER_STATUS)


def get_reranker_status() -> dict[str, object]:
    with _RERANKER_LOCK:
        return _set_reranker_status()


def _configured_local_model_path() -> str:
    path_value = str(config.RERANKER_LOCAL_MODEL_PATH or "").strip()
    if path_value:
        return str(Path(path_value).expanduser())
    return str(LOCAL_RERANKER_MODEL_PATH)


def _short_failure_detail(value: object) -> str:
    return " ".join(str(value or "").split())[:300]


def _load_cross_encoder_with_timeout(cross_encoder_class, model_ref: str, *, local_files_only: bool):
    timeout_seconds = float(config.RERANKER_LOAD_TIMEOUT_SECONDS)

    def _construct_model():
        if local_files_only:
            return cross_encoder_class(model_ref, local_files_only=True)
        return cross_encoder_class(model_ref)

    future = _MODEL_LOAD_EXECUTOR.submit(_construct_model)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"cross-encoder load timed out after {timeout_seconds:.1f}s") from exc


def _record_loaded_reranker(model, *, source: str, model_ref: str):
    global _RERANKER_MODEL, _reranker_instance, _RERANKER_LOAD_FAILED

    _RERANKER_MODEL = model
    _reranker_instance = model
    _RERANKER_LOAD_FAILED = False
    loaded_remote = source == "remote"
    _set_reranker_status(
        status="ready",
        load_attempted=True,
        load_failed=False,
        model_loaded=True,
        load_source=source,
        fallback_active=False,
        failure_reason="",
        reranker_loaded_local=not loaded_remote,
        reranker_loaded_remote=loaded_remote,
        reranker_fallback_active=False,
        reranker_load_failure_reason="",
    )
    log_event(
        "reranker_loaded_remote" if loaded_remote else "reranker_loaded_local",
        source=source,
        model=config.RERANKER_MODEL_NAME,
        model_ref=model_ref,
        local_model_path=config.RERANKER_LOCAL_MODEL_PATH,
        allow_remote_downloads=bool(config.RERANKER_ALLOW_DOWNLOAD),
        load_timeout_seconds=float(config.RERANKER_LOAD_TIMEOUT_SECONDS),
    )
    return model


def get_reranker():
    global _RERANKER_LOAD_ATTEMPTED

    if _reranker_instance is not None:
        return _reranker_instance

    with _RERANKER_LOCK:
        if _reranker_instance is not None:
            return _reranker_instance

        _RERANKER_LOAD_ATTEMPTED = True
        _set_reranker_status(
            status="loading",
            load_attempted=True,
            load_failed=False,
            fallback_active=False,
            failure_reason="",
        )

        cross_encoder_class = _cross_encoder_class()
        if not config.RERANKER_ENABLED:
            _set_reranker_status(status="failed", load_failed=True, failure_reason="disabled", reranker_load_failure_reason="disabled")
            raise RuntimeError("Reranker failed to load: RAG_RERANKER_ENABLED is false.")
        if cross_encoder_class is None:
            _set_reranker_status(status="failed", load_failed=True, failure_reason="sentence-transformers CrossEncoder is unavailable", reranker_load_failure_reason="sentence-transformers CrossEncoder is unavailable")
            raise RuntimeError("Reranker failed to load: sentence-transformers CrossEncoder is unavailable.")

        local_model_path = _configured_local_model_path()
        model_path = Path(local_model_path)
        if not model_path.exists():
            _set_reranker_status(status="failed", load_failed=True, failure_reason=f"Local reranker model missing at {model_path}", reranker_load_failure_reason=f"Local reranker model missing at {model_path}")
            raise RuntimeError(f"Reranker failed to load: Local reranker model missing at {model_path}")
        missing_files = [name for name in REQUIRED_LOCAL_RERANKER_FILES if not (model_path / name).exists()]
        if missing_files:
            _set_reranker_status(status="failed", load_failed=True, failure_reason=f"local reranker model missing files: {missing_files}", reranker_load_failure_reason=f"local reranker model missing files: {missing_files}")
            raise RuntimeError(f"Reranker failed to load: local reranker model missing files: {missing_files}")

        logger.info("[RERANKER_INIT] loading local reranker")
        start = time.time()
        try:
            model = _load_cross_encoder_with_timeout(
                cross_encoder_class,
                str(model_path),
                local_files_only=True,
            )
        except Exception as exc:
            detail = _short_failure_detail(exc)
            _set_reranker_status(status="failed", load_failed=True, failure_reason=detail, reranker_load_failure_reason=detail)
            raise RuntimeError(f"Reranker failed to load: {exc}") from exc
        logger.info("[RERANKER_READY] elapsed_ms=%s", round((time.time() - start) * 1000, 2))
        return _record_loaded_reranker(model, source="local_path", model_ref=str(model_path))


def _load_global_reranker_model():
    return get_reranker()


class CandidateReranker:
    def __init__(self) -> None:
        self._model = None
        self._load_attempted = False
        self._load_failed = False
        self._lock = RLock()

    def _sync_from_global_status(self):
        status = get_reranker_status()
        self._model = _RERANKER_MODEL
        self._load_attempted = bool(status.get("load_attempted"))
        self._load_failed = bool(status.get("load_failed"))
        return status

    def _load_model(self):
        model = get_reranker()
        self._sync_from_global_status()
        return model

    def warm_load(self) -> dict[str, object]:
        self._load_model()
        return self._sync_from_global_status()

    def status(self) -> dict[str, object]:
        return self._sync_from_global_status()

    def rerank_entries(self, question: str, entries, *, profile=None):
        model = get_reranker()
        reranked_entries = post_retrieval_rank_entries(question, entries, model=model, profile=profile)
        log_event(
            "RERANKING_STAGE",
            question=str(question or "")[:200],
            candidate_count=len(list(entries or [])),
            reranked_count=len(reranked_entries),
            cross_encoder_used=any(bool(entry.get("rerank_applied")) for entry in reranked_entries),
            rerank_stage_count=1 if reranked_entries else 0,
            profile_terms=list((profile or {}).get("specific_focus_terms") or ()),
        )
        return reranked_entries


@lru_cache(maxsize=1)
def get_candidate_reranker() -> CandidateReranker:
    return CandidateReranker()


def _reset_reranker_state_for_tests() -> None:
    global _RERANKER_MODEL
    global _reranker_instance
    global _RERANKER_LOAD_ATTEMPTED
    global _RERANKER_LOAD_FAILED

    with _RERANKER_LOCK:
        _RERANKER_MODEL = None
        _reranker_instance = None
        _RERANKER_LOAD_ATTEMPTED = False
        _RERANKER_LOAD_FAILED = False
        _RERANKER_STATUS.clear()
        _RERANKER_STATUS.update(_initial_reranker_status())
        get_candidate_reranker.cache_clear()
