from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from . import config
from .logging_utils import log_event
from .normalization import cached_normalize_text, chunk_id_key, document_text, document_text_hash, normalize_document_id
from .query_processing import (
    build_query_profile,
    _classify_policy_domain,
    _expansion_allowed_for_domains,
    compute_intent_coverage,
    intent_fusion_score,
    matched_intents_for_text,
)
from .scoring import raw_score_relevance
from .vector_store import accessible_snapshot_documents

_WORD_RE = re.compile(r"[a-z0-9]+")
_SHORT_TERM_ALLOWLIST = {"hr", "it"}
_EXACT_TERM_STOPWORDS = {
    *config.QUERY_STOPWORDS,
    *config.GENERIC_RELEVANCE_TERMS,
    "policy",
    "rule",
    "rules",
}
_SECURITY_INTENT_TERMS = {
    "acceptable",
    "access",
    "confidentiality",
    "integrity",
    "privacy",
    "security",
    "workstation",
}
_PREFERRED_SECTION_TERMS = {
    "acceptable use",
    "confidentiality",
    "information security",
    "objective",
    "purpose",
    "scope",
}
_LOW_VALUE_SECURITY_SECTIONS = {"password", "passphrase"}
_HEALTH_LEAVE_INTENT_TERMS = {"health", "ill", "illness", "medical", "sick", "unwell"}
_HEALTH_LEAVE_EXPANSIONS = ("sick", "sick leave", "medical", "medical leave", "illness", "health", "unwell")


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, float(value or 0.0)))


def _bounded_sigmoid_score(value: float, *, floor: float | None = None) -> float:
    try:
        numeric = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric):
        return 0.0
    threshold = float(config.MIN_ABSOLUTE_SCORE if floor is None else floor)
    if numeric < threshold:
        return 0.0
    bounded = max(0.0, min(1.0, numeric))
    lower = 1.0 / (1.0 + math.exp(0.0))
    upper = 1.0 / (1.0 + math.exp(-8.0 * (1.0 - threshold)))
    raw = 1.0 / (1.0 + math.exp(-8.0 * (bounded - threshold)))
    return _clamp_score((raw - lower) / max(upper - lower, 1e-9))


@lru_cache(maxsize=16384)
def _tokenize_text(text: str) -> tuple[str, ...]:
    return tuple(_WORD_RE.findall(cached_normalize_text(text or "")))


def _candidate_text(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return " ".join(
        part
        for part in (
            str(metadata.get("source_name") or metadata.get("source") or "").strip(),
            str(metadata.get("section_title") or metadata.get("section") or metadata.get("heading") or "").strip(),
            document_text(document),
        )
        if part
    ).strip()


def _candidate_section_text(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return cached_normalize_text(
        " ".join(
            str(metadata.get(key) or "").strip()
            for key in ("section_title", "section", "heading", "source_name", "source")
            if str(metadata.get(key) or "").strip()
        )
    )


def _candidate_key(document) -> tuple[str, object, str]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
        chunk_id_key(document) or document_text_hash(document)[:24],
    )


def _candidate_sort_key(document) -> tuple[str, int, int, str, str]:
    document_id, page, chunk_key = _candidate_key(document)
    try:
        page_number = int(page)
        page_kind = 0
        page_value = ""
    except (TypeError, ValueError):
        page_number = 0
        page_kind = 1
        page_value = "" if page is None else str(page)

    return (document_id, page_kind, page_number, page_value, chunk_key)


def _query_terms(profile) -> tuple[str, ...]:
    selected_terms = []
    seen_terms = set()
    for term in (
        profile.get("specific_focus_terms")
        or profile.get("grounding_query_terms")
        or profile.get("original_focus_terms")
        or profile.get("query_terms")
        or ()
    ):
        normalized_term = str(term or "").strip().lower()
        if not normalized_term:
            continue
        if normalized_term in _EXACT_TERM_STOPWORDS:
            continue
        if len(normalized_term) <= 2 and normalized_term not in _SHORT_TERM_ALLOWLIST:
            continue
        if normalized_term in seen_terms:
            continue
        selected_terms.append(normalized_term)
        seen_terms.add(normalized_term)
    return tuple(selected_terms[:10])


def _phrase_terms(profile) -> tuple[str, ...]:
    phrases = []
    seen_phrases = set()
    for phrase in (
        profile.get("priority_phrases")
        or profile.get("focus_phrases")
        or ()
    ):
        normalized_phrase = " ".join(str(phrase or "").lower().split()).strip()
        if not normalized_phrase or normalized_phrase in seen_phrases:
            continue
        phrases.append(normalized_phrase)
        seen_phrases.add(normalized_phrase)
    return tuple(phrases[:8])


def _exact_query_hits(text: str, query_terms) -> int:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return 0

    hit_count = 0
    for term in query_terms or ():
        if " " in term:
            if term in normalized_text:
                hit_count += 1
        elif re.search(rf"\b{re.escape(term)}\b", normalized_text):
            hit_count += 1
    return hit_count


def _exact_phrase_hits(text: str, phrases) -> int:
    normalized_text = cached_normalize_text(text or "")
    return sum(1 for phrase in (phrases or ()) if phrase and phrase in normalized_text)


def _policy_keyword_hits(text: str) -> int:
    tokens = set(_tokenize_text(text))
    return sum(1 for token in tokens if token in config.POLICY_PRIORITY_TERMS)


def _context_completeness(text: str) -> float:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return 0.0

    token_count = len(_tokenize_text(normalized_text))
    sentence_count = len([sentence for sentence in re.split(r"(?<=[.!?])\s+|\n+", normalized_text) if sentence.strip()])
    completeness = min(1.0, token_count / 80.0)
    if sentence_count >= 2:
        completeness += 0.12
    if normalized_text[-1:] in {".", "!", "?"}:
        completeness += 0.1
    if token_count >= 18:
        completeness += 0.08
    return _clamp_score(completeness)


def _semantic_overlap_score(profile, text: str, *, exact_hits: int, phrase_hits: int) -> float:
    query_terms = _query_terms(profile)
    if not query_terms:
        return 0.0

    text_tokens = set(_tokenize_text(text))
    term_hits = sum(1 for term in query_terms if term in text_tokens)
    term_overlap = term_hits / max(1, len(query_terms))
    phrase_overlap = min(1.0, (phrase_hits * 0.35) + (exact_hits * 0.08))

    normalized_question = cached_normalize_text((profile or {}).get("normalized_question") or "")
    health_leave_intent = (
        (profile or {}).get("intent_category") == "leave"
        and bool(_HEALTH_LEAVE_INTENT_TERMS & (set(query_terms) | set(normalized_question.split())))
    )
    health_leave_overlap = 0.0
    if health_leave_intent and {"sick", "medical", "illness", "health", "unwell"} & text_tokens:
        health_leave_overlap = 0.45

    return _clamp_score((0.62 * term_overlap) + (0.28 * phrase_overlap) + health_leave_overlap)


def _normalize_scores(values: dict[tuple[str, object, str], float]) -> dict[tuple[str, object, str], float]:
    if not values:
        return {}
    return {key: _bounded_sigmoid_score(float(value or 0.0)) for key, value in values.items()}


def _annotate_metadata(document, **metadata_updates):
    metadata = dict(getattr(document, "metadata", {}) or {})
    metadata.update(metadata_updates)
    document.metadata = metadata
    return document


def _adaptive_hybrid_weights(profile) -> tuple[float, float, float, float, float, float]:
    intent_category = str((profile or {}).get("intent_category") or "").strip().lower()
    normalized_question = cached_normalize_text((profile or {}).get("normalized_question") or "")
    is_security_like = intent_category == "security" or any(term in normalized_question for term in _SECURITY_INTENT_TERMS)
    is_remote_work = intent_category == "remote_work" or "work from home" in normalized_question or "remote work" in normalized_question
    if is_security_like or is_remote_work:
        return (0.62, 0.16, 0.10, 0.06, 0.04, 0.02)
    return (
        config.HYBRID_VECTOR_WEIGHT,
        config.HYBRID_BM25_WEIGHT,
        config.HYBRID_RRF_WEIGHT,
        config.HYBRID_EXACT_MATCH_WEIGHT,
        config.HYBRID_POLICY_BOOST_WEIGHT,
        config.HYBRID_COMPLETENESS_WEIGHT,
    )


def _section_relevance_boost(profile, document, *, exact_hits: int, phrase_hits: int) -> float:
    section_text = _candidate_section_text(document)
    if not section_text:
        return 0.0
    normalized_question = cached_normalize_text((profile or {}).get("normalized_question") or "")
    boost = 0.0
    if (profile or {}).get("asks_objective") and any(term in section_text for term in ("purpose", "objective")):
        boost += 0.08
    if any(term in section_text for term in _PREFERRED_SECTION_TERMS):
        boost += 0.05
    if (
        (profile or {}).get("intent_category") == "security"
        and any(term in section_text for term in _LOW_VALUE_SECURITY_SECTIONS)
        and "password" not in normalized_question
        and exact_hits + phrase_hits <= 1
    ):
        boost -= 0.12
    return max(-0.2, min(0.15, boost))


def _bm25_query_plans(profile) -> tuple[dict[str, object], ...]:
    intent_queries = tuple(profile.get("intent_queries") or ())
    if intent_queries:
        plans = []
        for item in intent_queries:
            if not isinstance(item, dict):
                continue
            terms = tuple(
                dict.fromkeys(
                    str(term or "").strip().lower()
                    for term in (item.get("terms") or ())
                    if str(term or "").strip()
                )
            )
            if not terms:
                continue
            plans.append(
                {
                    "intent": str(item.get("intent") or "").strip().lower(),
                    "weight": _clamp_score(float(item.get("weight") or 0.0)),
                    "terms": terms,
                }
            )
        if plans:
            total_weight = sum(float(plan["weight"] or 0.0) for plan in plans) or 1.0
            return tuple(
                {
                    **plan,
                    "weight": float(plan["weight"] or 0.0) / total_weight,
                }
                for plan in plans
            )

    query_terms = _query_terms(profile)
    if not query_terms:
        return ()
    return ({"intent": "", "weight": 1.0, "terms": query_terms},)


def _bm25_scores_for_terms(candidate_tokens, document_lengths, terms) -> dict[tuple[str, object, str], float]:
    term_list = tuple(dict.fromkeys(term for term in (terms or ()) if term))
    if not term_list or not candidate_tokens:
        return {}

    average_length = max(1.0, sum(document_lengths.values()) / max(1, len(document_lengths)))
    document_frequency = Counter()
    for term in term_list:
        for tokens in candidate_tokens.values():
            if term in tokens:
                document_frequency[term] += 1

    scores = {}
    for key, tokens in candidate_tokens.items():
        token_counter = Counter(tokens)
        bm25_score = 0.0
        for term in term_list:
            term_frequency = token_counter.get(term, 0)
            if term_frequency <= 0:
                continue
            df = max(0, int(document_frequency.get(term, 0)))
            idf = math.log(1.0 + ((len(candidate_tokens) - df + 0.5) / (df + 0.5)))
            numerator = term_frequency * (config.HYBRID_BM25_K1 + 1.0)
            denominator = term_frequency + config.HYBRID_BM25_K1 * (
                1.0 - config.HYBRID_BM25_B + config.HYBRID_BM25_B * (document_lengths[key] / average_length)
            )
            bm25_score += idf * (numerator / max(denominator, 1e-6))
        scores[key] = bm25_score
    return scores


def score_bm25_candidates(question: str, documents, *, limit: int | None = None):
    profile = build_query_profile(question)
    query_plans = _bm25_query_plans(profile)
    if not query_plans:
        return []
    query_terms = tuple(dict.fromkeys(term for plan in query_plans for term in plan.get("terms", ())))

    candidate_documents = [document for document in documents or [] if document is not None and document_text(document)]
    if not candidate_documents:
        return []

    candidate_tokens = {
        _candidate_key(document): _tokenize_text(_candidate_text(document))
        for document in candidate_documents
    }
    document_lengths = {
        key: max(1, len(tokens))
        for key, tokens in candidate_tokens.items()
    }

    bm25_scores = {key: 0.0 for key in candidate_tokens}
    intent_score_features = {key: {} for key in candidate_tokens}
    for plan in query_plans:
        plan_terms = tuple(plan.get("terms") or ())
        raw_plan_scores = _bm25_scores_for_terms(candidate_tokens, document_lengths, plan_terms)
        normalized_plan_scores = _normalize_scores(raw_plan_scores)
        plan_weight = float(plan.get("weight") or 0.0)
        plan_intent = str(plan.get("intent") or "").strip().lower()
        for key, normalized_score in normalized_plan_scores.items():
            weighted_score = float(normalized_score or 0.0) * plan_weight
            bm25_scores[key] = float(bm25_scores.get(key, 0.0) or 0.0) + weighted_score
            if plan_intent:
                intent_score_features.setdefault(key, {})[plan_intent] = round(float(normalized_score or 0.0), 6)

    candidate_features = {}
    phrase_terms = _phrase_terms(profile)
    requested_intents = tuple(
        dict.fromkeys(
            (
                profile.get("primary_intent"),
                *(profile.get("secondary_intents") or ()),
            )
        )
    )
    for document in candidate_documents:
        key = _candidate_key(document)
        candidate_text = _candidate_text(document)
        exact_hits = _exact_query_hits(candidate_text, query_terms)
        phrase_hits = _exact_phrase_hits(candidate_text, phrase_terms)
        policy_hits = _policy_keyword_hits(candidate_text)
        fusion_intent_score = intent_fusion_score(profile, candidate_text)
        matched_intents = matched_intents_for_text(candidate_text, requested_intents)
        intent_coverage_score = compute_intent_coverage(candidate_text, requested_intents)
        completeness = _context_completeness(candidate_text)
        bm25_score = float(bm25_scores.get(key, 0.0) or 0.0)
        bm25_score += min(0.35, exact_hits * 0.05)
        bm25_score += min(0.30, phrase_hits * 0.08)
        bm25_score += min(0.15, policy_hits * 0.02)
        bm25_score += min(0.24, fusion_intent_score * 0.24)
        bm25_score += min(0.20, intent_coverage_score * 0.20)
        bm25_score += completeness * 0.08
        bm25_scores[key] = bm25_score
        candidate_features[key] = {
            "exact_hits": exact_hits,
            "phrase_hits": phrase_hits,
            "policy_hits": policy_hits,
            "intent_fusion_score": fusion_intent_score,
            "intent_coverage_score": intent_coverage_score,
            "matched_intents": matched_intents,
            "intent_bm25_scores": intent_score_features.get(key) or {},
            "completeness": completeness,
        }

    normalized_bm25_scores = _normalize_scores(bm25_scores)
    ranked_candidates = []
    for document in candidate_documents:
        key = _candidate_key(document)
        normalized_score = normalized_bm25_scores.get(key, 0.0)
        if normalized_score <= 0.0:
            continue
        features = candidate_features.get(key) or {}
        exact_hits = int(features.get("exact_hits") or 0)
        phrase_hits = int(features.get("phrase_hits") or 0)
        policy_hits = int(features.get("policy_hits") or 0)
        fusion_intent_score = float(features.get("intent_fusion_score") or 0.0)
        intent_coverage_score = float(features.get("intent_coverage_score") or 0.0)
        matched_intents = tuple(features.get("matched_intents") or ())
        intent_bm25_scores = dict(features.get("intent_bm25_scores") or {})
        completeness = float(features.get("completeness") or 0.0)
        annotated_document = _annotate_metadata(
            document,
            raw_vector_score=(getattr(document, "metadata", {}) or {}).get("raw_vector_score"),
            bm25_raw_score=round(float(bm25_scores.get(key, 0.0) or 0.0), 6),
            bm25_score=round(float(normalized_score), 6),
            normalized_bm25_score=round(float(normalized_score), 6),
            exact_query_term_hits=exact_hits,
            exact_phrase_hits=phrase_hits,
            policy_keyword_hits=policy_hits,
            intent_fusion_score=round(float(fusion_intent_score), 4),
            intent_coverage_score=round(float(intent_coverage_score), 4),
            matched_intents=matched_intents,
            intent_bm25_scores=intent_bm25_scores,
            context_completeness=round(float(completeness), 4),
            retrieval_channels=tuple(sorted({*(getattr(document, "metadata", {}) or {}).get("retrieval_channels", ()), "bm25"})),
            hybrid_seed_score=max(
                float((getattr(document, "metadata", {}) or {}).get("hybrid_seed_score") or 0.0),
                float(normalized_score),
            ),
        )
        ranked_candidates.append((annotated_document, float(normalized_score)))

    ranked_candidates.sort(
        key=lambda item: (
            -float(item[1] or 0.0),
            _candidate_sort_key(item[0]),
        ),
    )
    return ranked_candidates[: int(limit or len(ranked_candidates))]


def retrieve_bm25_candidates(
    question: str,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
    *,
    limit: int | None = None,
):
    documents = accessible_snapshot_documents(tenant_id, scope, document_id, user_id)
    return score_bm25_candidates(question, documents, limit=limit)


def fuse_retrieval_candidates(question: str, vector_candidates, lexical_candidates, *, limit: int | None = None):
    vector_candidates = list(vector_candidates or [])
    lexical_candidates = list(lexical_candidates or [])
    profile = build_query_profile(question)
    query_terms = _query_terms(profile)
    phrase_terms = _phrase_terms(profile)
    merged_candidates = {}
    vector_scores = {}
    lexical_scores = {}
    rrf_scores = {}

    for vector_rank, (document, raw_score) in enumerate(vector_candidates, start=1):
        if document is None:
            continue
        key = _candidate_key(document)
        entry = merged_candidates.setdefault(
            key,
            {
                "document": document,
                "raw_vector_score": raw_score,
                "vector_rank": None,
                "lexical_rank": None,
            },
        )
        if entry["raw_vector_score"] is None or float(raw_score or 0.0) > float(entry["raw_vector_score"] or 0.0):
            entry["raw_vector_score"] = raw_score
        entry["vector_rank"] = min(entry["vector_rank"] or vector_rank, vector_rank)
        vector_scores[key] = max(float(vector_scores.get(key, 0.0) or 0.0), raw_score_relevance(raw_score))
        rrf_scores[key] = float(rrf_scores.get(key, 0.0) or 0.0) + (1.0 / (60.0 + vector_rank))

    for lexical_rank, (document, lexical_score) in enumerate(lexical_candidates, start=1):
        if document is None:
            continue
        key = _candidate_key(document)
        entry = merged_candidates.setdefault(
            key,
            {
                "document": document,
                "raw_vector_score": None,
                "vector_rank": None,
                "lexical_rank": None,
            },
        )
        entry["lexical_rank"] = min(entry["lexical_rank"] or lexical_rank, lexical_rank)
        lexical_scores[key] = max(float(lexical_scores.get(key, 0.0) or 0.0), _clamp_score(lexical_score))
        rrf_scores[key] = float(rrf_scores.get(key, 0.0) or 0.0) + (1.0 / (60.0 + lexical_rank))

    normalized_vector_scores = _normalize_scores(vector_scores)
    normalized_lexical_scores = _normalize_scores(lexical_scores)
    normalized_rrf_scores = _normalize_scores(rrf_scores)

    fused_candidates = []
    requested_intents = tuple(
        intent
        for intent in dict.fromkeys((profile.get("primary_intent"), *(profile.get("secondary_intents") or ())))
        if intent and intent != "generic"
    )
    for key, entry in merged_candidates.items():
        document = entry["document"]
        candidate_text = _candidate_text(document)
        exact_hits = max(
            int((getattr(document, "metadata", {}) or {}).get("exact_query_term_hits") or 0),
            _exact_query_hits(candidate_text, query_terms),
        )
        phrase_hits = max(
            int((getattr(document, "metadata", {}) or {}).get("exact_phrase_hits") or 0),
            _exact_phrase_hits(candidate_text, phrase_terms),
        )
        policy_hits = max(
            int((getattr(document, "metadata", {}) or {}).get("policy_keyword_hits") or 0),
            _policy_keyword_hits(candidate_text),
        )
        completeness = max(
            float((getattr(document, "metadata", {}) or {}).get("context_completeness") or 0.0),
            _context_completeness(candidate_text),
        )

        vector_component = normalized_vector_scores.get(key, 0.0)
        lexical_component = normalized_lexical_scores.get(key, 0.0)
        rrf_component = normalized_rrf_scores.get(key, 0.0)
        section_boost = _section_relevance_boost(profile, document, exact_hits=exact_hits, phrase_hits=phrase_hits)
        semantic_overlap = _semantic_overlap_score(
            profile,
            candidate_text,
            exact_hits=exact_hits,
            phrase_hits=phrase_hits,
        )
        fusion_intent_score = max(
            float((getattr(document, "metadata", {}) or {}).get("intent_fusion_score") or 0.0),
            intent_fusion_score(profile, candidate_text),
        )
        matched_intents = tuple(
            dict.fromkeys(
                (
                    *((getattr(document, "metadata", {}) or {}).get("matched_intents") or ()),
                    *matched_intents_for_text(candidate_text, requested_intents),
                )
            )
        )
        intent_coverage_score = max(
            float((getattr(document, "metadata", {}) or {}).get("intent_coverage_score") or 0.0),
            compute_intent_coverage(candidate_text, requested_intents),
        )
        vector_weight = 0.45
        bm25_weight = 0.35
        semantic_weight = 0.20
        final_raw_score = (
            (vector_weight * vector_component)
            + (bm25_weight * lexical_component)
            + (semantic_weight * semantic_overlap)
            + (0.20 * fusion_intent_score)
            + (0.18 * intent_coverage_score)
        )
        if profile.get("domains") and fusion_intent_score < 0.20:
            final_raw_score *= 0.65
        elif fusion_intent_score >= 0.65:
            final_raw_score += 0.08
        fusion_score = _clamp_score(final_raw_score + max(-0.08, min(0.08, section_boost)))
        retrieval_channels = set((getattr(document, "metadata", {}) or {}).get("retrieval_channels", ()))
        if entry.get("raw_vector_score") is not None:
            retrieval_channels.add("vector")
        if lexical_component > 0.0:
            retrieval_channels.add("bm25")
        seed_score = fusion_score

        annotated_document = _annotate_metadata(
            document,
            raw_vector_score=entry.get("raw_vector_score"),
            normalized_vector_score=round(float(vector_component), 6),
            normalized_bm25_score=round(float(lexical_component), 6),
            hybrid_rrf_score=round(float(rrf_component), 6),
            semantic_overlap_score=round(float(semantic_overlap), 6),
            intent_fusion_score=round(float(fusion_intent_score), 6),
            intent_coverage_score=round(float(intent_coverage_score), 6),
            matched_intents=matched_intents,
            hybrid_fusion_raw_score=round(float(final_raw_score), 6),
            hybrid_fusion_score=round(float(fusion_score), 6),
            hybrid_seed_score=round(float(seed_score), 6),
            exact_query_term_hits=int(exact_hits),
            exact_phrase_hits=int(phrase_hits),
            policy_keyword_hits=int(policy_hits),
            context_completeness=round(float(completeness), 4),
            section_relevance_boost=round(float(section_boost), 6),
            retrieval_channels=tuple(sorted(retrieval_channels)),
        )
        fused_candidates.append((annotated_document, float(seed_score)))
        log_event(
            "HYBRID_SCORE_BREAKDOWN",
            question=str(question or "")[:200],
            intent_category=str(profile.get("intent_category") or ""),
            document_id=normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
            page=(getattr(document, "metadata", {}) or {}).get("page"),
            vector_weight=round(float(vector_weight), 4),
            bm25_weight=round(float(bm25_weight), 4),
            semantic_weight=round(float(semantic_weight), 4),
            vector_score=round(float(vector_component), 4),
            bm25_score=round(float(lexical_component), 4),
            semantic_overlap=round(float(semantic_overlap), 4),
            intent_fusion_score=round(float(fusion_intent_score), 4),
            intent_coverage_score=round(float(intent_coverage_score), 4),
            matched_intents=list(matched_intents),
            rrf_score=round(float(rrf_component), 4),
            exact_hits=int(exact_hits),
            phrase_hits=int(phrase_hits),
            section_boost=round(float(section_boost), 4),
            final_raw_score=round(float(final_raw_score), 4),
            fusion_score=round(float(fusion_score), 4),
        )

    fused_candidates.sort(
        key=lambda item: (
            -float(item[1] or 0.0),
            _candidate_sort_key(item[0]),
        ),
    )
    limited_candidates = fused_candidates[: int(limit or len(fused_candidates))]
    log_event(
        "HYBRID_RETRIEVAL_FUSION",
        question=str(question or "")[:200],
        vector_count=len(vector_candidates),
        lexical_count=len(lexical_candidates),
        fused_count=len(limited_candidates),
        selected=[
            {
                "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
                "page": (getattr(document, "metadata", {}) or {}).get("page"),
                "seed_score": round(float(score or 0.0), 4),
                "vector_score": round(float((getattr(document, "metadata", {}) or {}).get("normalized_vector_score") or 0.0), 4),
                "bm25_score": round(float((getattr(document, "metadata", {}) or {}).get("normalized_bm25_score") or 0.0), 4),
                "semantic_overlap": round(float((getattr(document, "metadata", {}) or {}).get("semantic_overlap_score") or 0.0), 4),
                "intent_fusion_score": round(float((getattr(document, "metadata", {}) or {}).get("intent_fusion_score") or 0.0), 4),
                "intent_coverage_score": round(float((getattr(document, "metadata", {}) or {}).get("intent_coverage_score") or 0.0), 4),
                "matched_intents": list((getattr(document, "metadata", {}) or {}).get("matched_intents") or ()),
                "fusion_score": round(float((getattr(document, "metadata", {}) or {}).get("hybrid_fusion_score") or 0.0), 4),
                "exact_hits": int((getattr(document, "metadata", {}) or {}).get("exact_query_term_hits") or 0),
                "policy_hits": int((getattr(document, "metadata", {}) or {}).get("policy_keyword_hits") or 0),
                "channels": list((getattr(document, "metadata", {}) or {}).get("retrieval_channels") or ()),
            }
            for document, score in limited_candidates[: min(config.TOP_K_RESULTS, 5)]
        ],
    )
    return limited_candidates


def build_retry_queries(question: str) -> tuple[str, ...]:
    build_query_profile(question)
    log_event(
        "EXPANSION_SKIPPED",
        question=str(question or "")[:200],
        reason="recursive_dense_retry_disabled",
    )
    return ()
