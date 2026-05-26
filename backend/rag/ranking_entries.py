import math
import re

from backend.config import config
from .diversity import collapse_items, select_diverse_items
from .logging_utils import log_event, log_pipeline_trace
from .normalization import candidate_sort_key, normalize_document_id
from .query_processing import build_query_profile, intent_fusion_score
from .reranking import entry_keyword_boost, entry_section_penalty, get_candidate_reranker, rerank_question_key
from .scoring import (
    detailed_keyword_score,
    document_group_key,
    has_numeric_content,
    has_policy_rule_content,
    has_quantity_content,
    keyword_overlap_score,
    matched_policy_domains,
    numeric_focus_proximity_score,
    raw_score_relevance,
    reference_page_penalty,
    section_relevance_score,
    title_keyword_boost,
)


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


def _optional_float(value):
    try:
        if value is None:
            return None
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    except (TypeError, ValueError):
        return None


def _sanitize_pipeline_score(value, *, field: str, document=None):
    metadata = getattr(document, "metadata", {}) or {}
    document_id = normalize_document_id(metadata.get("document_id"))
    if value is None:
        log_event(
            "INVALID_SCORE_SANITIZED",
            field=field,
            document_id=document_id,
            raw_value=None,
            sanitized_value=0.0,
        )
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        log_event(
            "INVALID_SCORE_SANITIZED",
            field=field,
            document_id=document_id,
            raw_value=str(value)[:80],
            sanitized_value=None,
        )
        return None
    if not math.isfinite(numeric):
        log_event(
            "INVALID_SCORE_SANITIZED",
            field=field,
            document_id=document_id,
            raw_value=str(value)[:80],
            sanitized_value=None,
        )
        return None
    return numeric


def _first_score(item, keys, *, default: float = 0.0) -> float:
    for key in keys:
        value = _optional_float(item.get(key))
        if value is not None:
            return _clamp_score(value)
    return _clamp_score(default)


def _weighted_rank_score(*, vector_similarity: float, keyword_score: float, title_boost: float, raw_score) -> float:
    if raw_score is None:
        return _clamp_score((0.8 * float(keyword_score)) + (0.2 * float(title_boost)))
    return _clamp_score(
        (0.6 * float(vector_similarity))
        + (0.25 * float(keyword_score))
        + (0.15 * float(title_boost))
    )


def _passes_vector_similarity_gate(item) -> bool:
    if item is None:
        return False
    raw_score = item.get("raw_score")
    if raw_score is None:
        return True
    if float(item.get("vector_similarity", 0.0) or 0.0) >= float(config.MIN_VECTOR_SIMILARITY):
        return True
    lexical_signal = float(item.get("normalized_bm25_score", item.get("bm25_score", 0.0)) or 0.0)
    exact_match_signal = (
        int(item.get("exact_query_term_hits", 0) or 0) > 0
        or int(item.get("exact_phrase_hits", 0) or 0) > 0
        or int(item.get("phrase_match_count", 0) or 0) > 0
    )
    if lexical_signal >= 0.55 and exact_match_signal:
        return True
    if exact_match_signal and float(item.get("hybrid_seed_score", 0.0) or 0.0) >= float(config.MIN_COMBINED_SCORE_THRESHOLD):
        return True
    return False


def _ranking_score(item) -> float:
    return _first_score(
        item,
        (
            "final_score",
            "selection_score",
            "rerank_score",
            "fallback_rerank_score",
            "retrieval_score",
            "normalized_score",
            "hybrid_score",
            "combined_relevance",
            "similarity",
            "score",
        ),
    )


_KEYWORD_INTENT_TERMS = {
    "responsibilities",
    "responsibility",
    "roles",
    "role",
    "policy",
}


def _keyword_intent_multiplier(profile) -> float:
    normalized_question = str(profile.get("normalized_question") or "").strip().lower()
    query_terms = {
        str(term or "").strip().lower()
        for term in (
            profile.get("specific_focus_terms")
            or profile.get("original_focus_terms")
            or profile.get("query_terms")
            or ()
        )
    }
    if any(term in query_terms for term in _KEYWORD_INTENT_TERMS):
        return 1.3
    if any(term in normalized_question for term in _KEYWORD_INTENT_TERMS):
        return 1.2
    if profile.get("is_policy_query"):
        return 1.1
    return 1.0


def _selection_focus_terms(profile) -> tuple[str, ...]:
    ignored_terms = {"all", "any", "does", "do", "happens", "happen", "happened", "what", "when", "where", "which", "who", "why", "how"}
    focus_terms = []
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
        focus_terms.append(normalized_term)

    if len(focus_terms) > 1:
        focus_terms = [term for term in focus_terms if term != "leave"] or focus_terms
    return tuple(dict.fromkeys(focus_terms))


def _metadata_reranked_for_question(metadata: dict, profile) -> bool:
    if not isinstance(metadata, dict):
        return False
    stage_count = int(metadata.get("rerank_stage_count") or 0)
    if stage_count <= 0:
        return False
    current_key = rerank_question_key((profile or {}).get("normalized_question") or "")
    return bool(current_key and metadata.get("rerank_question_key") == current_key)


def _term_in_text(term: str, normalized_text: str) -> bool:
    if not term or not normalized_text:
        return False
    if " " in term:
        return term in normalized_text
    return re.search(rf"\b{re.escape(term)}\b", normalized_text) is not None


def _priority_keyword_boost(item, profile) -> float:
    if item.get("keyword_boost") is not None:
        return float(item.get("keyword_boost") or 0.0)
    return entry_keyword_boost(item, profile=profile)


def domain_filter(document, profile):
    metadata = getattr(document, "metadata", {}) or {}
    source_name = str(metadata.get("source_name") or "").strip().lower()
    normalized_name = re.sub(r"[^a-z0-9]+", " ", source_name).strip()
    source_terms = set(normalized_name.split())

    # Also pull keywords from page_content if source_name is missing (e.g. old Qdrant data)
    page_text = str(getattr(document, "page_content", "") or "").lower()
    normalized_page = re.sub(r"[^a-z0-9]+", " ", page_text).strip()
    page_terms = set(normalized_page.split())
    combined_text = f"{normalized_name} {normalized_page}".strip()

    def has_any_term(terms) -> bool:
        return bool((source_terms | page_terms) & set(terms))

    def has_any_phrase(phrases) -> bool:
        return any(phrase in combined_text for phrase in phrases)

    if profile.get("domain_hint") == "leave_policy":
        return has_any_term(
            {
                "casual",
                "encashment",
                "holiday",
                "holidays",
                "leave",
                "lapse",
                "maternity",
                "paternity",
                "privilege",
                "sick",
                "unwell",
                "unused",
            }
        ) or has_any_phrase(("leave policy", "leave application", "leave without pay"))

    if profile.get("domain_hint") == "security_policy":
        return has_any_term(
            {
                "access",
                "authentication",
                "availability",
                "confidentiality",
                "credentials",
                "data",
                "integrity",
                "it",
                "password",
                "passwords",
                "privacy",
                "security",
                "technology",
                "unauthorized",
                "workstation",
            }
        ) or has_any_phrase(
            (
                "acceptable use",
                "data privacy",
                "information security",
                "information technology",
                "security policy",
            )
        )

    if profile.get("domain_hint") == "remote_work_policy":
        return has_any_term({"discipline", "home", "productivity", "remote", "standards", "telework", "wfh", "working"}) or has_any_phrase(
            ("work from home", "working from home", "remote work")
        )

    if profile.get("domain_hint") == "compliance_policy":
        return has_any_term(
            {
                "code",
                "compliance",
                "conduct",
                "disciplinary",
                "ethical",
                "ethics",
                "guidelines",
                "violation",
                "violated",
            }
        ) or has_any_phrase(("code of conduct", "disciplinary action", "ethical behavior", "ethical behaviour"))

    return True


def _filter_candidates_by_domain(candidates, profile):
    return [
        (document, score)
        for document, score in list(candidates or [])
        if document is not None and domain_filter(document, profile)
    ]


def _looks_like_toc_page(page_text: str, raw_page_text: str) -> bool:
    return (
        "chapter" in page_text
        or "table of contents" in page_text
        or "...." in raw_page_text
    )


def _matches_main_keyword(profile, source_text: str, page_text: str, source_terms, page_terms) -> bool:
    for keyword in profile.get("main_keywords") or ():
        normalized_keyword = str(keyword or "").strip().lower()
        if not normalized_keyword:
            continue
        if " " in normalized_keyword:
            if normalized_keyword in source_text or normalized_keyword in page_text:
                return True
            continue
        if normalized_keyword in source_terms or normalized_keyword in page_terms:
            return True
    return False


def _contains_any(text: str, phrases) -> bool:
    normalized_text = str(text or "").strip().lower()
    return any(phrase in normalized_text for phrase in phrases)


def _section_intent_boost(profile, source_text: str, page_text: str) -> float:
    boost = 0.0
    normalized_question = str(profile.get("normalized_question") or "")
    intent_category = str(profile.get("intent_category") or "").strip().lower()
    intent_set = {intent_category, *(profile.get("secondary_intents") or ())}
    query_terms = {
        str(term or "").strip().lower()
        for term in (profile.get("original_query_terms") or profile.get("query_terms") or ())
        if str(term or "").strip()
    }

    if profile.get("asks_applicability"):
        if _contains_any(page_text, ("applicability of the policy", "apply to", "applies to", "scope")):
            boost += 0.65
        if _contains_any(page_text, ("all employees", "members of itd", "wide dissemination", "strict adherence")):
            boost += 0.35

    if profile.get("asks_objective") or profile.get("asks_reason"):
        if _contains_any(page_text, ("nature and purpose", "purpose", "objective", "intended to assist")):
            boost += 0.65
        if _contains_any(page_text, ("introduction", "importance of documenting", "unambiguous", "transparent")):
            boost += 0.25

    if "it policy" in normalized_question and _contains_any(f"{source_text} {page_text}", ("it policy", "information technology policy")):
        boost += 0.25

    if "security" in intent_set:
        if _contains_any(page_text, ("confidentiality integrity availability", "confidentiality", "integrity", "availability")):
            boost += 0.45
        if _contains_any(page_text, ("information security", "data privacy", "unauthorized access", "protect data")):
            boost += 0.35
        if _contains_any(page_text[:700], ("purpose", "objective", "scope", "information security", "confidentiality")):
            boost += 0.20
        if "password" not in normalized_question and _contains_any(page_text, ("password", "passphrase")) and not _contains_any(
            page_text,
            ("confidentiality", "integrity", "availability", "privacy", "unauthorized"),
        ):
            boost -= 0.35

    if "remote_work" in intent_set:
        if _contains_any(page_text, ("work from home", "working from home", "remote work")):
            boost += 0.55
        if _contains_any(page_text, ("productivity", "discipline", "standards", "confidentiality")):
            boost += 0.30

    if "compliance" in intent_set:
        if _contains_any(page_text, ("code of conduct", "ethical behavior", "ethical behaviour", "ethics")):
            boost += 0.55
        if _contains_any(page_text, ("disciplinary action", "compliance", "guidelines")):
            boost += 0.25

    if "leave" in intent_set:
        if {"unused", "casual", "sick"} & query_terms and _contains_any(page_text, ("unused casual", "unused sick", "lapse", "laps")):
            boost += 0.45
        if "unwell" in query_terms and _contains_any(page_text, ("sick leave", "unwell", "illness", "medical")):
            boost += 0.50
        if {"holiday", "holidays"} & query_terms and _contains_any(page_text, ("prefixed", "suffixed", "prefix", "suffix")):
            boost += 0.40
        if {"exhausted", "balance", "balances"} & query_terms and _contains_any(page_text, ("leave without pay", "loss of pay", "lop", "prior consent")):
            boost += 0.50

    if "reimbursement" in intent_set:
        if _contains_any(page_text, ("expense reimbursement", "reimbursement", "reimburse", "claim", "conveyance")):
            boost += 0.50
        if _contains_any(page_text, ("travel reimbursement", "allowance", "expenses")):
            boost += 0.30

    if "approval" in intent_set:
        if _contains_any(page_text, ("manager approval", "prior approval", "approval workflow", "approval", "approvals")):
            boost += 0.45
        if _contains_any(page_text, ("request", "requests", "approved", "consent")):
            boost += 0.25

    if profile.get("asks_password_guidance") or "password" in normalized_question:
        if _contains_any(page_text, ("password controls", "password construction", "password protection")):
            boost += 0.7
        if _contains_any(
            page_text,
            (
                "minimum of",
                "special character",
                "non alphabetic",
                "non-alphabetic",
                "number",
                "passwords would not be shared",
                "passwords would not be stored",
                "changed at least every thirty",
            ),
        ):
            boost += 0.45

    return boost


def build_candidate_entry(profile, document, raw_score):
    if not domain_filter(document, profile):
        return None

    metadata = getattr(document, "metadata", {}) or {}
    sanitized_raw_score = _sanitize_pipeline_score(raw_score, field="raw_score", document=document)
    if sanitized_raw_score is None:
        return None
    raw_score = sanitized_raw_score
    already_reranked = _metadata_reranked_for_question(metadata, profile)
    prior_final_score = _optional_float(metadata.get("final_score")) if already_reranked else None
    prior_rerank_score = _optional_float(metadata.get("rerank_score")) if already_reranked else None
    prior_fallback_rerank_score = _optional_float(metadata.get("fallback_rerank_score")) if already_reranked else None
    prior_cross_encoder_score = _optional_float(metadata.get("cross_encoder_score")) if already_reranked else None
    source_text = re.sub(r"[^a-z0-9]+", " ", (document.metadata.get("source_name", "") or "").lower()).strip()
    raw_page_text = (document.page_content or "").lower()
    page_text = re.sub(r"[^a-z0-9]+", " ", raw_page_text).strip()
    if _looks_like_toc_page(page_text, raw_page_text):
        return None
    if "forward" in (profile.get("phrase_query_terms") or ()) and "forward" in page_text and "leave" not in page_text:
        return None

    source_terms = set(source_text.split())
    page_terms = set(page_text.split())
    effective_terms = profile["ranked_terms"] or profile["query_terms"]
    query_terms = set(profile.get("query_terms", []))
    phrase_query_terms = profile.get("phrase_query_terms") or profile.get("query_terms") or ()
    full_query = profile["normalized_question"]
    phrase_match = 1 if full_query and full_query in page_text else 0
    bigram_match = 0
    for index in range(len(phrase_query_terms) - 1):
        phrase = f"{phrase_query_terms[index]} {phrase_query_terms[index + 1]}".strip()
        if phrase and phrase in page_text:
            bigram_match += 1

    source_match_count = sum(1 for term in effective_terms if term in source_text)
    phrase_match_count = sum(1 for phrase in profile["priority_phrases"] if phrase in source_text or phrase in page_text)
    focus_phrase_match_count = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in source_text or phrase in page_text)
    anchor_source_matches = len(profile["anchor_term_set"] & source_terms)
    anchor_content_matches = len(profile["anchor_term_set"] & page_terms)
    original_focus_source_matches = len(profile["original_focus_term_set"] & source_terms)
    original_focus_content_matches = len(profile["original_focus_term_set"] & page_terms)
    lexical_score = detailed_keyword_score(profile, document)
    base_keyword_score = _clamp_score(keyword_overlap_score(profile, document))
    keyword_intent_multiplier = _keyword_intent_multiplier(profile)
    normalized_bm25_score = _clamp_score(float(metadata.get("normalized_bm25_score", metadata.get("bm25_score", 0.0)) or 0.0))
    semantic_overlap_score = _clamp_score(float(metadata.get("semantic_overlap_score", 0.0) or 0.0))
    keyword_score = _clamp_score(((base_keyword_score * keyword_intent_multiplier) * 0.7) + (normalized_bm25_score * 0.3))
    raw_vector_score = metadata.get("raw_vector_score", raw_score)
    vector_similarity = _clamp_score(raw_score_relevance(raw_vector_score) if raw_vector_score is not None else 0.0)
    hybrid_seed_score = _clamp_score(float(metadata.get("hybrid_seed_score", raw_score_relevance(raw_score) if raw_score is not None else 0.0) or 0.0))
    hybrid_rrf_score = _clamp_score(float(metadata.get("hybrid_rrf_score", 0.0) or 0.0))
    lexical_similarity = min(1.0, lexical_score / config.LEXICAL_SIMILARITY_DIVISOR) if lexical_score > 0 else 0.0
    title_boost = title_keyword_boost(profile, document)
    matched_domains = matched_policy_domains(profile, source_text, page_text)
    section_score = section_relevance_score(profile, page_text, source_text)
    title_match_count = sum(1 for term in effective_terms if term in source_text)
    has_numeric_signal = has_numeric_content(page_text)
    has_quantity_signal = has_quantity_content(page_text)
    has_policy_signal = has_policy_rule_content(page_text)
    numeric_focus_score = numeric_focus_proximity_score(profile, page_text)
    section_intent_boost = _section_intent_boost(profile, source_text, page_text)
    exact_specific_focus_matches = len(profile["specific_focus_term_set"] & page_terms)
    reference_penalty = reference_page_penalty(document)
    exact_query_term_hits = int(metadata.get("exact_query_term_hits", 0) or 0)
    exact_phrase_hits = int(metadata.get("exact_phrase_hits", 0) or 0)
    policy_keyword_hits = int(metadata.get("policy_keyword_hits", 0) or 0)
    fusion_intent_score = max(
        _clamp_score(float(metadata.get("intent_fusion_score", 0.0) or 0.0)),
        intent_fusion_score(profile, f"{source_text} {page_text}"),
    )
    intent_coverage_score = _clamp_score(float(metadata.get("intent_coverage_score", 0.0) or 0.0))
    final_document_score = _clamp_score(float(metadata.get("final_document_score", 0.0) or 0.0))
    chunk_distribution_score = _clamp_score(float(metadata.get("chunk_distribution_score", 0.0) or 0.0))
    document_diversity_score = _clamp_score(float(metadata.get("diversity_score", 0.0) or 0.0))
    matched_intents = tuple(metadata.get("matched_intents") or ())
    context_completeness = _clamp_score(float(metadata.get("context_completeness", 0.0) or 0.0))
    retrieval_channels = tuple(metadata.get("retrieval_channels") or ())
    any_keyword_match = bool(query_terms & page_terms) or bool(query_terms & source_terms) or exact_query_term_hits > 0
    direct_keyword_boost = 0.30 if any_keyword_match else 0.0
    leave_phrase_boost = 0.0
    if "leave" in full_query and "casual leave" in page_text and "sick leave" in page_text:
        leave_phrase_boost += 0.22
    entitlement_boost = 0.0
    if "entitlement" in page_text or "entitlements" in page_text:
        entitlement_boost += 0.18
        if profile.get("asks_numeric_answer") or "leave" in full_query:
            entitlement_boost += 0.12
    domain_boost = min(0.20, 0.08 * len(matched_domains))
    section_quality_boost = min(0.18, max(0.0, float(section_score)) / 180.0)
    policy_signal_boost = 0.08 if has_policy_signal else 0.0
    numeric_signal_boost = 0.12 if profile.get("asks_numeric_answer") and has_quantity_signal else 0.0
    reference_penalty_score = min(0.25, max(0.0, float(reference_penalty)) / 200.0)
    numeric_score = 0
    if profile.get("asks_numeric_answer"):
        if has_quantity_signal:
            numeric_score += 55
        else:
            numeric_score -= 12
        if has_policy_signal:
            numeric_score += 18

    content_terms = set(page_text.lower().split())
    exact_term_matches = max(len(query_terms & content_terms), exact_query_term_hits)
    exact_focus_boost = min(0.18, (0.06 * exact_specific_focus_matches) + (0.02 * exact_term_matches))
    intent_boost = exact_term_matches * 0.15
    main_keyword_match = _matches_main_keyword(profile, source_text, page_text, source_terms, page_terms)
    requires_strict_phrase_gate = len(phrase_query_terms) > 1 and bool(profile.get("main_keywords"))
    phrase_boost = 0.0
    if phrase_match:
        phrase_boost += 0.3
    phrase_boost += 0.15 * float(bigram_match)
    phrase_boost += 0.1 * float(focus_phrase_match_count)
    phrase_boost += min(0.24, exact_phrase_hits * 0.12)
    for phrase in profile.get("priority_phrases", []):
        if phrase in page_text.lower():
            phrase_boost += 0.3
    similarity = (
        0.5 * max(vector_similarity, 0.3)
        + 0.25 * float(keyword_score)
        + intent_boost
        + phrase_boost
        + section_intent_boost
    )
    if "password" in full_query and "password" in page_text.lower():
        similarity += 0.4
    if "leave" in full_query and "leave" in page_text.lower():
        similarity += 0.2
    if profile.get("asks_numeric_answer") and any(char.isdigit() for char in raw_page_text):
        similarity += 0.25
    if exact_term_matches == 0 and phrase_boost == 0:
        similarity *= 0.3
    similarity = _clamp_score(similarity)
    base_similarity = _clamp_score((0.7 * vector_similarity) + (0.3 * keyword_score))
    normalized_phrase_boost = min(0.24, max(0.0, float(phrase_boost)))
    normalized_section_intent_boost = min(0.18, max(0.0, float(section_intent_boost)) * 0.25)
    raw_hybrid_score = (
        (0.38 * max(vector_similarity, hybrid_seed_score))
        + (0.18 * float(keyword_score))
        + (0.08 * lexical_similarity)
        + (0.07 * normalized_bm25_score)
        + (0.05 * title_boost)
        + (0.04 * hybrid_rrf_score)
        + direct_keyword_boost
        + normalized_phrase_boost
        + domain_boost
        + min(0.12, fusion_intent_score * 0.12)
        + exact_focus_boost
        + section_quality_boost
        + normalized_section_intent_boost
        + numeric_signal_boost
        + policy_signal_boost
        + leave_phrase_boost
        + entitlement_boost
        + min(0.06, policy_keyword_hits * 0.01)
        + (0.04 * context_completeness)
        - reference_penalty_score
    )
    raw_retrieval_score = float(metadata.get("hybrid_fusion_raw_score", raw_hybrid_score) or 0.0)
    hybrid_score = _clamp_score(raw_hybrid_score)
    weighted_score = max(
        _weighted_rank_score(
        vector_similarity=max(vector_similarity, hybrid_seed_score if "vector" in retrieval_channels else vector_similarity),
        keyword_score=keyword_score,
        title_boost=title_boost,
        raw_score=raw_score,
        ),
        _clamp_score(
            (0.42 * max(vector_similarity, hybrid_seed_score))
            + (0.2 * keyword_score)
            + (0.14 * normalized_bm25_score)
            + (0.06 * hybrid_rrf_score)
            + min(0.08, exact_query_term_hits * 0.02)
            + min(0.04, policy_keyword_hits * 0.01)
            + min(0.08, fusion_intent_score * 0.08)
            + (0.04 * context_completeness)
        ),
    )
    similarity = weighted_score
    retrieval_score = _clamp_score(float(metadata.get("normalized_score", metadata.get("retrieval_score", hybrid_score)) or 0.0))
    combined_relevance = prior_final_score if prior_final_score is not None else max(weighted_score, hybrid_score, hybrid_seed_score, final_document_score)
    has_privilege_terms = (
        "privilege" in page_terms
        or "pl" in page_terms
        or "earned leave" in page_text
    )
    privilege_guard = _needs_privilege_guard(profile)
    if isinstance(metadata, dict):
        metadata["vector_similarity"] = round(float(vector_similarity), 4)
        metadata["keyword_score"] = round(float(keyword_score), 4)
        metadata["title_boost"] = round(float(title_boost), 4)
        metadata["hybrid_score"] = round(float(hybrid_score), 4)
        metadata["raw_hybrid_score"] = round(float(raw_hybrid_score), 4)
        metadata["raw_retrieval_score"] = round(float(raw_retrieval_score), 4)
        metadata["semantic_overlap_score"] = round(float(semantic_overlap_score), 4)
        metadata["hybrid_seed_score"] = round(float(hybrid_seed_score), 4)
        metadata["normalized_bm25_score"] = round(float(normalized_bm25_score), 4)
        metadata["hybrid_rrf_score"] = round(float(hybrid_rrf_score), 4)
        metadata["context_completeness"] = round(float(context_completeness), 4)
        metadata["exact_query_term_hits"] = int(exact_query_term_hits)
        metadata["exact_phrase_hits"] = int(exact_phrase_hits)
        metadata["policy_keyword_hits"] = int(policy_keyword_hits)
        metadata["intent_fusion_score"] = round(float(fusion_intent_score), 4)
        metadata["intent_coverage_score"] = round(float(intent_coverage_score), 4)
        metadata["final_document_score"] = round(float(final_document_score), 4)
        metadata["chunk_distribution_score"] = round(float(chunk_distribution_score), 4)
        metadata["matched_intents"] = matched_intents
        if not already_reranked:
            metadata["final_score"] = round(float(combined_relevance), 4)
            metadata["score"] = round(float(combined_relevance), 4)
    return {
        "document": document,
        "raw_score": raw_score,
        "lexical_score": lexical_score,
        "lexical_similarity": lexical_similarity,
        "anchor_source_matches": anchor_source_matches,
        "anchor_content_matches": anchor_content_matches,
        "original_focus_source_matches": original_focus_source_matches,
        "original_focus_content_matches": original_focus_content_matches,
        "source_match_count": source_match_count,
        "phrase_match_count": phrase_match_count,
        "focus_phrase_match_count": focus_phrase_match_count,
        "base_keyword_score": base_keyword_score,
        "keyword_intent_multiplier": keyword_intent_multiplier,
        "keyword_score": keyword_score,
        "vector_similarity": vector_similarity,
        "hybrid_seed_score": hybrid_seed_score,
        "normalized_bm25_score": normalized_bm25_score,
        "hybrid_rrf_score": hybrid_rrf_score,
        "semantic_overlap_score": semantic_overlap_score,
        "base_similarity": base_similarity,
        "weighted_score": weighted_score,
        "raw_retrieval_score": raw_retrieval_score,
        "raw_hybrid_score": raw_hybrid_score,
        "retrieval_score": retrieval_score,
        "normalized_score": retrieval_score,
        "hybrid_score": hybrid_score,
        "similarity": similarity,
        "score": similarity,
        "combined_relevance": combined_relevance,
        "final_score": combined_relevance,
        "rerank_score": prior_rerank_score,
        "fallback_rerank_score": prior_fallback_rerank_score,
        "cross_encoder_score": prior_cross_encoder_score,
        "already_reranked": already_reranked,
        "rerank_stage_count": int(metadata.get("rerank_stage_count") or 0) if already_reranked else 0,
        "document_id": normalize_document_id(document.metadata.get("document_id")),
        "document_group": document_group_key(document),
        "matched_policy_domains": matched_domains,
        "section_score": section_score,
        "title_match_count": title_match_count,
        "title_boost": title_boost,
        "has_numeric_signal": has_numeric_signal,
        "has_quantity_signal": has_quantity_signal,
        "has_policy_signal": has_policy_signal,
        "numeric_score": numeric_score,
        "numeric_focus_score": numeric_focus_score,
        "section_intent_boost": section_intent_boost,
        "specific_focus_matches": exact_specific_focus_matches,
        "reference_penalty": reference_penalty,
        "exact_term_matches": exact_term_matches,
        "exact_query_term_hits": exact_query_term_hits,
        "exact_phrase_hits": exact_phrase_hits,
        "policy_keyword_hits": policy_keyword_hits,
        "intent_fusion_score": fusion_intent_score,
        "intent_coverage_score": intent_coverage_score,
        "final_document_score": final_document_score,
        "matched_intents": matched_intents,
        "intent_boost": intent_boost,
        "phrase_boost": phrase_boost,
        "direct_keyword_boost": direct_keyword_boost,
        "leave_phrase_boost": leave_phrase_boost,
        "entitlement_boost": entitlement_boost,
        "domain_boost": domain_boost,
        "phrase_match": phrase_match,
        "bigram_match": bigram_match,
        "main_keyword_match": main_keyword_match,
        "requires_strict_phrase_gate": requires_strict_phrase_gate,
        "has_privilege_terms": has_privilege_terms,
        "privilege_guard": privilege_guard,
        "context_completeness": context_completeness,
        "retrieval_channels": retrieval_channels,
        "deduplicated": False,
        "diversity_score": document_diversity_score,
        "chunk_distribution_score": chunk_distribution_score,
    }


def _needs_privilege_guard(profile) -> bool:
    if not profile:
        return False
    terms = {str(term).strip().lower() for term in (profile.get("query_terms") or ())}
    phrases = [str(phrase).strip().lower() for phrase in (profile.get("priority_phrases") or ())]
    if "privilege" in terms or "pl" in terms:
        return True
    if "earned" in terms and "leave" in terms:
        return True
    for phrase in phrases:
        if "privilege" in phrase or "earned leave" in phrase or phrase == "pl":
            return True
    return False


def is_relevant(entry):
    return (
        float(entry.get("keyword_score", 0.0)) > 0.0
        or int(entry.get("phrase_match_count", 0)) > 0
        or int(entry.get("phrase_match", 0)) > 0
        or int(entry.get("bigram_match", 0)) > 0
        or float(entry.get("section_score", 0.0)) > 0.0
    )


def _is_low_quality_vector(entry) -> bool:
    return (
        float(entry.get("keyword_score", 0.0)) == 0.0
        and float(entry.get("vector_similarity", 0.0)) < 0.2
    )


def _fails_final_safety(entry) -> bool:
    return (
        float(entry.get("keyword_score", 0.0)) == 0.0
        and int(entry.get("phrase_match_count", 0)) == 0
        and int(entry.get("phrase_match", 0)) == 0
        and int(entry.get("bigram_match", 0)) == 0
    )


def filter_relevant_entries(entries):
    scored_entries = [
        item
        for item in entries
        if item is not None and _passes_vector_similarity_gate(item)
    ]
    return sorted(
        scored_entries,
        key=lambda item: (
            -_ranking_score(item),
            -float(item.get("section_intent_boost", 0.0) or 0.0),
            -int(item.get("exact_term_matches", 0) or 0),
            -float(item.get("phrase_boost", 0.0) or 0.0),
            -float(item.get("keyword_score", 0.0) or 0.0),
            float(item["raw_score"]) if item.get("raw_score") is not None else 1_000_000.0,
            candidate_sort_key(item["document"]),
        ),
    )


def has_direct_relevance_evidence(entry) -> bool:
    return any(
        (
            entry["anchor_source_matches"] > 0,
            entry["anchor_content_matches"] > 0,
            entry["source_match_count"] > 0,
            entry["phrase_match_count"] > 0,
        )
    )


def has_anchor_relevance_evidence(entry) -> bool:
    return any(
        (
            entry["anchor_source_matches"] > 0,
            entry["anchor_content_matches"] > 0,
            entry["phrase_match_count"] > 0,
        )
    )


def candidate_similarity_payload(entries, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    payload = []
    seen_document_ids = set()
    for entry in list(entries or []):
        document_id = normalize_document_id(entry["document"].metadata.get("document_id"))
        if document_id and document_id in seen_document_ids:
            continue
        if document_id:
            seen_document_ids.add(document_id)
        payload.append(
            {
                "document_id": document_id,
                "page": entry["document"].metadata.get("page"),
                "source_name": entry["document"].metadata.get("source_name"),
                "similarity": round(float(entry["similarity"]), 4),
                "base_similarity": round(float(entry.get("base_similarity", entry["similarity"])), 4),
                "hybrid_score": round(float(entry.get("hybrid_score", entry["similarity"])), 4),
                "raw_score": round(float(entry.get("raw_score")), 4) if entry.get("raw_score") is not None else None,
                "raw_retrieval_score": round(float(entry.get("raw_retrieval_score", entry.get("raw_hybrid_score", 0.0)) or 0.0), 4),
                "normalized_score": round(float(entry.get("normalized_score", entry.get("retrieval_score", 0.0)) or 0.0), 4),
                "final_score": round(float(entry.get("final_score") if entry.get("final_score") is not None else _ranking_score(entry)), 4),
                "rerank_score": round(float(entry.get("rerank_score") if entry.get("rerank_score") is not None else entry["similarity"]), 4),
                "cross_encoder_score": (
                    round(float(entry["cross_encoder_score"]), 4)
                    if entry.get("cross_encoder_score") is not None
                    else None
                ),
                "fallback_rerank_score": round(float(entry.get("fallback_rerank_score", 0.0) or 0.0), 4),
                "keyword_boost": round(float(entry.get("keyword_boost", 0.0) or 0.0), 4),
                "section_penalty": round(float(entry.get("section_penalty", 0.0) or 0.0), 4),
                "keyword_score": round(float(entry.get("keyword_score", 0.0)), 4),
                "hybrid_seed_score": round(float(entry.get("hybrid_seed_score", 0.0) or 0.0), 4),
                "normalized_bm25_score": round(float(entry.get("normalized_bm25_score", 0.0) or 0.0), 4),
                "semantic_overlap_score": round(float(entry.get("semantic_overlap_score", 0.0) or 0.0), 4),
                "hybrid_rrf_score": round(float(entry.get("hybrid_rrf_score", 0.0) or 0.0), 4),
                "lexical_score": int(entry["lexical_score"]),
                "title_boost": round(float(entry.get("title_boost", 0.0)), 4),
                "vector_similarity": round(float(entry["vector_similarity"]), 4),
                "phrase_match": int(entry.get("phrase_match", 0)),
                "bigram_match": int(entry.get("bigram_match", 0)),
                "exact_query_term_hits": int(entry.get("exact_query_term_hits", 0) or 0),
                "exact_phrase_hits": int(entry.get("exact_phrase_hits", 0) or 0),
                "policy_keyword_hits": int(entry.get("policy_keyword_hits", 0) or 0),
                "context_completeness": round(float(entry.get("context_completeness", 0.0) or 0.0), 4),
                "retrieval_channels": list(entry.get("retrieval_channels") or ()),
                "matched_policy_domains": list(entry.get("matched_policy_domains") or ()),
                "deduplicated": bool(entry.get("deduplicated", False)),
                "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                "diversity_multiplier": round(float(entry.get("diversity_multiplier", 1.0) or 1.0), 4),
                "rerank_stage_count": int(entry.get("rerank_stage_count", 0) or 0),
            }
        )
        if len(payload) >= limit:
            break
    return payload


def select_ranked_candidates(entries, *, profile=None):
    if not entries:
        return []

    profile = profile or {}
    gated_entries = [
        item
        for item in list(entries or [])
        if _passes_vector_similarity_gate(item)
    ]
    if not gated_entries:
        log_pipeline_trace(
            stage="selection",
            input_count=len(list(entries or [])),
            output_count=0,
            removed_reason="vector_similarity_threshold",
            scores=candidate_similarity_payload(entries),
        )
        return []

    def selection_score(item) -> float:
        return _first_score(item, ("final_score", "selection_score", "rerank_score", "retrieval_score", "normalized_score", "hybrid_score", "combined_relevance", "similarity"))

    def ranking_key(item):
        return (
            -selection_score(item),
            -float(item.get("keyword_boost", _priority_keyword_boost(item, profile)) or 0.0),
            float(item.get("section_penalty", entry_section_penalty(item, profile=profile)) or 0.0),
            -float(item.get("section_intent_boost", 0.0) or 0.0),
            -float(item.get("context_completeness", 0.0) or 0.0),
            -int(item.get("exact_term_matches", 0) or 0),
            -float(item.get("keyword_score", 0.0) or 0.0),
            -float(item.get("phrase_boost", 0.0) or 0.0),
            float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
            candidate_sort_key(item["document"]),
        )

    deduped_entries, dedupe_info = collapse_items(
        gated_entries,
        document_getter=lambda item: item["document"],
        score_getter=selection_score,
    )
    for item in deduped_entries:
        item["deduplicated"] = bool(item.get("deduplicated", False) or dedupe_info.get("deduplicated"))

    ranked_entries = sorted(deduped_entries, key=ranking_key)
    if not ranked_entries:
        log_pipeline_trace(
            stage="selection",
            input_count=len(entries),
            output_count=0,
            removed_reason="ranking_selection_empty",
            scores=candidate_similarity_payload(gated_entries),
        )
        return []

    max_results = min(len(ranked_entries), max(config.MIN_DIVERSE_CHUNKS, min(config.TOP_K_RESULTS, config.FINAL_CONTEXT_CHUNKS, 5)))
    min_results = min(len(ranked_entries), config.MIN_DIVERSE_CHUNKS)
    selected_entries = select_diverse_items(
        ranked_entries,
        document_getter=lambda item: item["document"],
        relevance_getter=selection_score,
        max_results=max_results,
        min_results=max_results if len(ranked_entries) <= max_results else min_results,
    )
    if not selected_entries:
        selected_entries = ranked_entries[:max(1, max_results)]
    selection_metrics = _score_distribution_metrics(selected_entries)
    same_doc_penalty_count = sum(
        1
        for item in selected_entries
        if float(item.get("diversity_multiplier", 1.0) or 1.0) < 1.0
    )

    log_event(
        "FINAL_SELECTED_DOCS",
        deduplicated=bool(dedupe_info.get("deduplicated")),
        removed_page_duplicates=int(dedupe_info.get("removed_page_duplicates", 0) or 0),
        removed_near_duplicates=int(dedupe_info.get("removed_near_duplicates", 0) or 0),
        same_doc_penalty_count=int(same_doc_penalty_count),
        **selection_metrics,
        final_selected_docs=[
            {
                "document_id": normalize_document_id((item["document"].metadata or {}).get("document_id")),
                "page": (item["document"].metadata or {}).get("page"),
                "score": round(float(selection_score(item) or 0.0), 4),
                "diversity_score": round(float(item.get("diversity_score", 0.0) or 0.0), 4),
                "deduplicated": bool(item.get("deduplicated", False)),
            }
            for item in selected_entries
        ],
    )
    log_pipeline_trace(
        stage="selection",
        input_count=len(gated_entries),
        output_count=len(selected_entries),
        removed_reason="ranking_selection_mmr",
        scores=candidate_similarity_payload(selected_entries),
    )
    return selected_entries[:max_results]


def dedupe_vector_candidates(candidates):
    candidate_list = list(candidates or [])
    deduped_candidates, dedupe_info = collapse_items(
        candidate_list,
        document_getter=lambda item: item[0],
        score_getter=lambda item: item[1] if item[1] is not None else 0.0,
    )
    sorted_candidates = sorted(
        deduped_candidates,
        key=lambda item: (
            -float(item[1] if item[1] is not None else -1.0),
            candidate_sort_key(item[0]),
        ),
    )
    candidate_trace = [
        {
            "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
            "page": (getattr(document, "metadata", {}) or {}).get("page"),
            "score": round(float(score), 6) if score is not None else None,
        }
        for document, score in sorted_candidates[: config.RAW_VECTOR_LOG_LIMIT]
    ]

    input_count = len(candidate_list)
    output_count = len(sorted_candidates)
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="deduplication",
        input_count=input_count,
        output_count=output_count,
        removed_reason="content_hash+near_duplicate",
        deduplicated=bool(dedupe_info.get("deduplicated")),
        removed_page_duplicates=int(dedupe_info.get("removed_page_duplicates", 0) or 0),
        removed_near_duplicates=int(dedupe_info.get("removed_near_duplicates", 0) or 0),
        drop_point=bool(int(input_count) > 0 and int(output_count) == 0),
    )
    log_pipeline_trace(
        stage="deduplication",
        input_count=input_count,
        output_count=output_count,
        removed_reason="content_hash+near_duplicate",
        candidates=candidate_trace,
    )
    return sorted_candidates


def _apply_hybrid_score_spread(entries):
    entry_list = list(entries or [])
    if not entry_list:
        return entry_list

    raw_scores = [float(entry.get("raw_retrieval_score", entry.get("raw_hybrid_score", entry.get("hybrid_score", 0.0))) or 0.0) for entry in entry_list]
    current_scores = [float(entry.get("hybrid_score", 0.0) or 0.0) for entry in entry_list]
    saturated_count = sum(1 for score in current_scores if score >= 0.95)
    max_raw = max(raw_scores)
    min_raw = min(raw_scores)

    for entry, raw_score in zip(entry_list, raw_scores):
        if math.isclose(max_raw, min_raw):
            spread_score = _clamp_score(raw_score)
        else:
            spread_score = _clamp_score((raw_score - min_raw) / (max_raw - min_raw))
        weighted_score = float(entry.get("weighted_score", entry.get("similarity", 0.0)) or 0.0)
        final_score = entry.get("final_score") if entry.get("already_reranked") else max(weighted_score, spread_score)
        entry["hybrid_score"] = spread_score
        entry["normalized_score"] = spread_score
        entry["retrieval_score"] = spread_score
        entry["combined_relevance"] = final_score
        entry["final_score"] = final_score
        entry["score"] = final_score
        entry["similarity"] = spread_score
        metadata = getattr(entry["document"], "metadata", {}) or {}
        if isinstance(metadata, dict):
            metadata["raw_retrieval_score"] = round(float(raw_score), 4)
            metadata["raw_hybrid_score"] = round(float(entry.get("raw_hybrid_score", raw_score) or 0.0), 4)
            metadata["hybrid_score"] = round(float(spread_score), 4)
            metadata["normalized_score"] = round(float(spread_score), 4)
            metadata["retrieval_score"] = round(float(spread_score), 4)
            if not entry.get("already_reranked"):
                metadata["final_score"] = round(float(final_score), 4)
                metadata["score"] = round(float(final_score), 4)

    log_event(
        "HYBRID_SCORE_SPREAD_NORMALIZED",
        input_count=len(entry_list),
        saturated_count=saturated_count,
        min_raw=round(float(min_raw), 4),
        max_raw=round(float(max_raw), 4),
        method="dynamic_minmax_0_1",
    )
    return entry_list


def _score_distribution_metrics(entries) -> dict[str, object]:
    entry_list = list(entries or [])
    scores = [_ranking_score(entry) for entry in entry_list]
    if not scores:
        return {
            "score_std_dev": 0.0,
            "score_entropy": 0.0,
            "vector_weight_ratio": 0.0,
            "bm25_weight_ratio": 0.0,
            "document_diversity_ratio": 0.0,
            "rerank_stage_count": 0,
        }
    mean_score = sum(scores) / len(scores)
    variance = sum((score - mean_score) ** 2 for score in scores) / len(scores)
    positive_total = sum(max(0.0, score) for score in scores)
    if positive_total > 0.0 and len(scores) > 1:
        entropy = -sum(
            (score / positive_total) * math.log(max(score / positive_total, 1e-12), 2)
            for score in scores
            if score > 0.0
        )
        entropy = entropy / max(1.0, math.log(len(scores), 2))
    else:
        entropy = 0.0
    vector_total = sum(float(entry.get("vector_similarity", 0.0) or 0.0) for entry in entry_list)
    bm25_total = sum(float(entry.get("normalized_bm25_score", entry.get("bm25_score", 0.0)) or 0.0) for entry in entry_list)
    signal_total = vector_total + bm25_total
    document_ids = {
        normalize_document_id((entry["document"].metadata or {}).get("document_id"))
        for entry in entry_list
        if normalize_document_id((entry["document"].metadata or {}).get("document_id"))
    }
    return {
        "score_std_dev": round(math.sqrt(variance), 4),
        "score_entropy": round(float(entropy), 4),
        "vector_weight_ratio": round(float(vector_total / signal_total), 4) if signal_total > 0.0 else 0.0,
        "bm25_weight_ratio": round(float(bm25_total / signal_total), 4) if signal_total > 0.0 else 0.0,
        "document_diversity_ratio": round(float(len(document_ids) / max(1, len(entry_list))), 4),
        "rerank_stage_count": max((int(entry.get("rerank_stage_count") or 0) for entry in entry_list), default=0),
    }


def _log_ranking_safety_metrics(question: str, stage: str, entries) -> None:
    metrics = _score_distribution_metrics(entries)
    log_event(
        "RANKING_SAFETY_METRICS",
        question=str(question or "")[:200],
        stage=stage,
        candidate_count=len(list(entries or [])),
        **metrics,
    )
    if metrics["score_std_dev"] < 0.03 and len(list(entries or [])) >= 3:
        log_event(
            "RANKING_COLLAPSE_WARNING",
            question=str(question or "")[:200],
            stage=stage,
            score_std_dev=metrics["score_std_dev"],
            score_entropy=metrics["score_entropy"],
            candidate_count=len(list(entries or [])),
        )


def scored_candidate_entries(question: str, candidates, *, strict_scope: bool = False, apply_rerank: bool = True):
    profile = build_query_profile(question)
    domain_candidates = _filter_candidates_by_domain(dedupe_vector_candidates(candidates), profile)
    all_entries = []
    for document, raw_score in domain_candidates:
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            all_entries.append(entry)
    all_entries = _apply_hybrid_score_spread(all_entries)
    _log_ranking_safety_metrics(question, "hybrid_normalization", all_entries)
    for entry in all_entries:
        combined_relevance = entry.get("combined_relevance")
        if combined_relevance is None:
            combined_relevance = entry.get("similarity", 0.0)
        entry["combined_relevance"] = float(combined_relevance)
    entries = filter_relevant_entries(all_entries)

    input_count = len(all_entries)
    output_count = len(entries)
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="ranking",
        input_count=input_count,
        output_count=output_count,
        removed_reason="score_thresholds",
        strict_scope=bool(strict_scope),
        drop_point=bool(int(input_count) > 0 and int(output_count) == 0),
    )
    if input_count > 0 and output_count == 0:
        log_event(
            "DROP_POINT_DETECTED",
            stage="ranking",
            strict_scope=bool(strict_scope),
        )
    log_pipeline_trace(
        stage="ranking",
        input_count=input_count,
        output_count=output_count,
        removed_reason="score_thresholds",
        strict_scope=bool(strict_scope),
        scores=candidate_similarity_payload(entries),
    )
    request_key = rerank_question_key(profile.get("normalized_question") or question)
    already_reranked = bool(entries) and all(
        bool(entry.get("already_reranked"))
        or (
            int(((entry["document"].metadata or {}).get("rerank_stage_count") or 0)) > 0
            and (entry["document"].metadata or {}).get("rerank_question_key") == request_key
        )
        for entry in entries
    )
    if apply_rerank and not already_reranked:
        reranked_entries = get_candidate_reranker().rerank_entries(question, entries, profile=profile)
        rerank_applied = any(bool(entry.get("rerank_applied")) for entry in reranked_entries)
        rerank_stage_count = 1 if reranked_entries else 0
        log_event(
            "RETRIEVAL_PIPELINE_STAGE",
            stage_name="reranking",
            input_count=len(entries),
            output_count=len(reranked_entries),
            removed_reason="rerank_reordering",
            strict_scope=bool(strict_scope),
            drop_point=False,
            rerank_applied=rerank_applied,
            rerank_stage_count=rerank_stage_count,
        )
        log_pipeline_trace(
            stage="reranking",
            input_count=len(entries),
            output_count=len(reranked_entries),
            removed_reason="rerank_reordering",
            strict_scope=bool(strict_scope),
            rerank_applied=rerank_applied,
            rerank_stage_count=rerank_stage_count,
            scores=candidate_similarity_payload(reranked_entries),
        )
    else:
        reranked_entries = list(entries)
        rerank_stage_count = max((int(entry.get("rerank_stage_count") or 0) for entry in reranked_entries), default=0)
        if apply_rerank and already_reranked:
            log_event(
                "RERANKING_STAGE_SKIPPED",
                question=str(question or "")[:200],
                reason="already_reranked_for_request",
                candidate_count=len(reranked_entries),
                rerank_stage_count=rerank_stage_count,
            )
    _log_ranking_safety_metrics(question, "post_rerank", reranked_entries)

    return select_ranked_candidates(reranked_entries, profile=profile)


def rank_candidate_matches(question: str, candidates, *, strict_scope: bool = False, apply_rerank: bool = True):
    return [
        (item["document"], item["raw_score"])
        for item in scored_candidate_entries(question, candidates, strict_scope=strict_scope, apply_rerank=apply_rerank)
    ]
