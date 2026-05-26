import math
import re

from backend.core import RETRIEVAL_EMPTY_MESSAGE
from backend.rag import config as rag_config
from backend.rag.answer_formatter import (
    direct_policy_answer_from_context,
    extract_consistent_numeric_answer,
    extractive_answer_from_context,
    format_answer_section,
    query_needs_numeric_answer,
)
from backend.rag.query_processing import build_query_profile, compute_intent_coverage, matched_intents_for_text
from backend.rag.source_provenance import (
    freeze_final_context_sources,
    source_lines_from_sources,
    validate_displayed_sources,
)
from backend.services.citation_sync_service import (
    build_source_entry,
    prepare_source_payloads,
)

from .query_support import (
    NOT_FOUND_IN_DOCUMENT_MESSAGE,
    answer_supported_by_context,
    empty_answer_payload,
    fallback_answer_from_context,
    format_context_for_llm,
    group_context_documents,
    is_not_found_answer,
    normalized_source_payload,
    normalized_response_answer,
    strip_answer_prefix,
    support_terms,
)

_LIST_MARKER_ONLY_RE = re.compile(r"^(?:[-*]+|\d+[.)]?)$")
_INFERENCE_MARKERS = (
    "implies",
    "suggests",
    "not explicitly stated",
    "it is not explicitly stated",
    "therefore",
)


def _document_lookup_name(document) -> str:
    source_entry = build_source_entry(document)
    return str(
        source_entry.get("document_name")
        or source_entry.get("source_name")
        or (getattr(document, "metadata", {}) or {}).get("source_name")
        or "Unknown source"
    ).strip()


def _document_pages(documents) -> list[int]:
    pages = []
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        raw_pages = metadata.get("page_references") or ()
        for page in raw_pages:
            if isinstance(page, int) and page not in pages:
                pages.append(page)
        source_page = build_source_entry(document).get("page_number")
        if isinstance(source_page, int) and source_page not in pages:
            pages.append(source_page)
    return sorted(pages)


def _coverage_requested(question: str) -> bool:
    normalized_question = " ".join(str(question or "").lower().split())
    return bool(
        re.search(r"\b(which|what)\b.*\b(?:documents?|policy documents?)\b", normalized_question)
        or re.search(r"\bwhich\b.*\bpolicies\b", normalized_question)
        or "indexed documents" in normalized_question
        or "document coverage" in normalized_question
    )


def _document_coverage_rows(question: str, documents) -> list[dict[str, object]]:
    profile = build_query_profile(question)
    requested_intents = tuple(
        intent
        for intent in dict.fromkeys((profile.get("primary_intent"), *(profile.get("secondary_intents") or ())))
        if intent and intent != "generic"
    )
    if not requested_intents:
        return []

    grouped = {}
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        source_entry = build_source_entry(document)
        group_key = (
            str(metadata.get("document_id") or source_entry.get("document_id") or "").strip()
            or _document_lookup_name(document).lower()
        )
        group = grouped.setdefault(
            group_key,
            {
                "name": _document_lookup_name(document),
                "documents": [],
                "text": [],
                "metadata_intents": [],
            },
        )
        group["documents"].append(document)
        group["text"].append(str(getattr(document, "page_content", "") or ""))
        group["metadata_intents"].extend(list(metadata.get("matched_intents") or ()))

    rows = []
    for group in grouped.values():
        text = " ".join(group["text"])
        matched_intents = tuple(
            dict.fromkeys(
                [
                    *[intent for intent in group["metadata_intents"] if intent in requested_intents],
                    *matched_intents_for_text(text, requested_intents),
                ]
            )
        )
        coverage = max(
            compute_intent_coverage(text, requested_intents),
            len(matched_intents) / max(1, len(requested_intents)),
        )
        if coverage <= 0.0:
            continue
        rows.append(
            {
                "name": group["name"],
                "matched_intents": matched_intents,
                "coverage": round(float(coverage), 4),
                "pages": _document_pages(group["documents"]),
                "confidence": max(
                    (
                        float((getattr(document, "metadata", {}) or {}).get("confidence") or 0.0)
                        for document in group["documents"]
                    ),
                    default=0.0,
                ),
            }
        )

    rows.sort(
        key=lambda item: (
            -float(item["coverage"] or 0.0),
            -len(item["matched_intents"]),
            -float(item["confidence"] or 0.0),
            str(item["name"]).lower(),
        )
    )
    return rows


def document_coverage_answer_from_context(question: str, documents) -> str:
    if not _coverage_requested(question):
        return ""
    rows = _document_coverage_rows(question, documents)
    if not rows:
        return ""

    lines = ["The following indexed documents are relevant:"]
    for index, row in enumerate(rows, start=1):
        matched = tuple(row.get("matched_intents") or ())
        if len(matched) == 1:
            coverage_text = f"Covers {matched[0]}."
        else:
            coverage_text = "Covers " + ", ".join(matched[:-1]) + f", and {matched[-1]}."
        pages = row.get("pages") or []
        page_text = f" Pages: {', '.join(str(page) for page in pages)}." if pages else ""
        lines.extend(
            [
                "",
                f"{index}. {row['name']}",
                f"   - {coverage_text}{page_text}",
            ]
        )
    return "\n".join(lines).strip()


def _answer_denies_covered_intent(answer_text: str, question: str, documents) -> bool:
    normalized_answer = " ".join(str(answer_text or "").lower().split())
    if not normalized_answer or not any(marker in normalized_answer for marker in ("neither mentions", "does not mention", "do not mention", "not mention")):
        return False

    rows = _document_coverage_rows(question, documents)
    covered_intents = {
        intent
        for row in rows
        for intent in tuple(row.get("matched_intents") or ())
    }
    return any(intent in normalized_answer for intent in covered_intents)


def grounded_answer_from_context(question: str, context: str, documents, *, allow_chunk_fallback: bool = True) -> tuple[str, str]:
    grounded_context = context or format_context_for_llm(documents)
    coverage_answer = document_coverage_answer_from_context(question, documents)
    if coverage_answer:
        return coverage_answer, "document_coverage"

    direct_answer = direct_policy_answer_from_context(question, grounded_context)
    if direct_answer:
        return direct_answer, "extractive_context"

    numeric_answer = extract_consistent_numeric_answer(question, grounded_context)
    if numeric_answer:
        return numeric_answer, "numeric_consensus"

    extractive_answer = extractive_answer_from_context(question, grounded_context)
    if extractive_answer and answer_supported_by_context(extractive_answer, question, grounded_context):
        return extractive_answer, "extractive_context"

    if allow_chunk_fallback:
        chunk_fallback = strip_answer_prefix(fallback_answer_from_context(documents))
        if chunk_fallback:
            return chunk_fallback, "chunk_fallback"
    return "", "no_context"


def source_groups_for_answer(documents, answer_text: str, *, max_sources: int = 4):
    answer_terms = support_terms(answer_text)
    selected_groups = []
    for group in group_context_documents(documents, max_documents=max_sources, max_chunks_per_document=1):
        group_terms = support_terms(" ".join(group.get("chunks") or []))
        if not answer_terms or (answer_terms & group_terms):
            selected_groups.append(group)
    if selected_groups:
        return selected_groups[:max_sources]
    return group_context_documents(documents, max_documents=max_sources, max_chunks_per_document=1)


def _document_source_name(document) -> str:
    return str(build_source_entry(document).get("source_name") or "").strip()


def _document_source_page(document) -> int | None:
    return build_source_entry(document).get("page_number")


def _numeric_score(value) -> float:
    try:
        numeric = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _question_context_overlap(question: str, context: str) -> int:
    return len(support_terms(question) & support_terms(context))


def _documents_have_relevant_context(question: str, context: str, documents) -> bool:
    if not list(documents or []):
        return False

    if _question_context_overlap(question, context) >= 2:
        return True

    medium_confidence_by_document: dict[str, int] = {}
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        vector_similarity = _numeric_score(metadata.get("vector_similarity"))
        final_score = _numeric_score(
            metadata.get("final_score", metadata.get("selection_score", metadata.get("score", metadata.get("rerank_score"))))
        )
        keyword_score = _numeric_score(metadata.get("keyword_score"))
        document_overlap = _question_context_overlap(question, getattr(document, "page_content", "") or "")
        document_key = str(
            metadata.get("document_id")
            or metadata.get("canonical_document_id")
            or metadata.get("source_name")
            or metadata.get("document_name")
            or ""
        ).strip()
        if vector_similarity >= float(rag_config.MIN_VECTOR_SIMILARITY):
            return True
        if final_score >= float(rag_config.MIN_RELEVANT_ANSWER_SCORE):
            return True
        if keyword_score >= 0.4 and document_overlap >= 1:
            return True
        if document_key and final_score >= max(float(rag_config.MIN_RELEVANT_ANSWER_SCORE) - 0.08, 0.25) and document_overlap >= 1:
            medium_confidence_by_document[document_key] = medium_confidence_by_document.get(document_key, 0) + 1
            if medium_confidence_by_document[document_key] >= 2:
                return True

    return False


def _document_source_ranking(document, answer_text: str, *, index: int) -> tuple[float, float, float, int]:
    metadata = getattr(document, "metadata", {}) or {}
    rerank_score = metadata.get("final_score", metadata.get("selection_score", metadata.get("rerank_score", metadata.get("cross_encoder_score"))))
    score = metadata.get("score", metadata.get("final_score", metadata.get("combined_relevance", metadata.get("cross_encoder_score", 0.0))))
    answer_terms = support_terms(answer_text)
    document_terms = support_terms(str(getattr(document, "page_content", "") or ""))
    overlap = float(len(answer_terms & document_terms))
    return (
        float(rerank_score is not None),
        _numeric_score(rerank_score if rerank_score is not None else score),
        _numeric_score(score) + overlap,
        _numeric_score(score),
        -int(index),
    )


def _format_source_line(document_name: str, page: int | None) -> str:
    return f"{document_name} - Page {page}" if page is not None else document_name


_CITATION_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+){0,4}|[A-Z]{2,}|\d+(?:\.\d+)?)\b"
)
_GENERIC_CITATION_TERMS = {
    "answer",
    "available",
    "based",
    "company",
    "condition",
    "conditions",
    "document",
    "documents",
    "employee",
    "employees",
    "following",
    "information",
    "policy",
    "provided",
    "source",
    "sources",
}


def _source_page(source: dict) -> object:
    return source.get("page_number") if source.get("page_number") is not None else source.get("page")


def _source_document_name(source: dict) -> str:
    return str(source.get("source_name") or source.get("document_name") or "").strip()


def _source_text(source: dict) -> str:
    return " ".join(str(source.get("chunk_text") or source.get("text") or "").split()).strip()


def _citation_terms(text: str) -> set[str]:
    return {
        term
        for term in support_terms(text)
        if term not in _GENERIC_CITATION_TERMS
    }


def _citation_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", str(text or "")))


def _citation_entities(text: str) -> set[str]:
    entities = set()
    for match in _CITATION_ENTITY_RE.finditer(str(text or "")):
        entity = " ".join(match.group(0).lower().split()).strip()
        if entity and entity not in _GENERIC_CITATION_TERMS:
            entities.add(entity)
    return entities


def _source_identity_key(source: dict, *, fallback_index: int = 0) -> tuple[str, object]:
    document_key = str(
        source.get("document_id")
        or source.get("source_name")
        or source.get("document_name")
        or fallback_index
    ).strip()
    return document_key, _source_page(source)


def _merge_page_sources(sources) -> list[dict[str, object]]:
    grouped: dict[tuple[str, object], dict[str, object]] = {}
    for index, raw_source in enumerate(sources or [], start=1):
        source = dict(raw_source or {})
        source_text = _source_text(source)
        if not source_text:
            continue

        key = _source_identity_key(source, fallback_index=index)
        existing = grouped.get(key)
        if existing is None:
            source["_merged_chunk_texts"] = [source_text]
            grouped[key] = source
            continue

        existing_score = _numeric_score(existing.get("score"))
        source_score = _numeric_score(source.get("score"))
        if source_score > existing_score:
            source["_merged_chunk_texts"] = existing.get("_merged_chunk_texts", []) + [source_text]
            grouped[key] = source
        else:
            existing.setdefault("_merged_chunk_texts", []).append(source_text)

    merged_sources = []
    for source in grouped.values():
        chunk_texts = []
        seen_texts = set()
        for chunk_text in source.pop("_merged_chunk_texts", []):
            normalized = " ".join(str(chunk_text or "").split()).strip()
            if normalized and normalized not in seen_texts:
                seen_texts.add(normalized)
                chunk_texts.append(normalized)
        if chunk_texts:
            source["chunk_text"] = " ".join(chunk_texts)
        merged_sources.append(source)
    return merged_sources


def _source_grounding_score(source: dict, answer_text: str, *, index: int) -> tuple[bool, tuple[float, float, float, float, int]]:
    answer_terms = _citation_terms(answer_text)
    source_terms = _citation_terms(_source_text(source))
    if not answer_terms or not source_terms:
        return False, (0.0, 0.0, 0.0, 0.0, -index)

    overlap = answer_terms & source_terms
    overlap_count = len(overlap)
    overlap_ratio = overlap_count / max(1, len(answer_terms))
    answer_numbers = _citation_numbers(answer_text)
    source_numbers = _citation_numbers(_source_text(source))
    number_overlap = answer_numbers & source_numbers
    answer_entities = _citation_entities(answer_text)
    source_text_lower = _source_text(source).lower()
    entity_overlap = {
        entity
        for entity in answer_entities
        if entity in source_text_lower
    }

    required_overlap = min(4, max(2, len(answer_terms) // 6))
    if overlap_count < required_overlap and overlap_ratio < 0.24:
        return False, (0.0, overlap_ratio, float(overlap_count), _numeric_score(source.get("score")), -index)
    if answer_numbers and not number_overlap:
        return False, (0.0, overlap_ratio, float(overlap_count), _numeric_score(source.get("score")), -index)
    if answer_entities and not entity_overlap and overlap_count < required_overlap + 2:
        return False, (0.0, overlap_ratio, float(overlap_count), _numeric_score(source.get("score")), -index)

    score = (
        float(overlap_count)
        + (overlap_ratio * 6.0)
        + (len(number_overlap) * 4.0)
        + (len(entity_overlap) * 2.0)
    )
    return True, (
        score,
        overlap_ratio,
        float(overlap_count),
        _numeric_score(source.get("score")),
        -index,
    )


def _grounded_sources_for_answer(source_entries, answer_text: str, *, max_sources: int = 1) -> list[dict[str, object]]:
    grounded = []
    for index, source in enumerate(_merge_page_sources(source_entries), start=1):
        valid, ranking = _source_grounding_score(source, answer_text, index=index)
        if not valid:
            continue
        source = dict(source)
        source["line"] = source.get("line") or _format_source_line(_source_document_name(source), _source_page(source))
        source["document"] = source.get("document") or _source_document_name(source)
        grounded.append((ranking, source))

    grounded.sort(key=lambda item: item[0], reverse=True)
    final_display_citations = [source for _ranking, source in grounded[: max(0, int(max_sources or 0))]]
    return prepare_source_payloads(final_display_citations)


def top_source_for_answer(documents, answer_text: str, *, fallback_lines=None, final_context_sources=None) -> dict[str, object] | None:
    context_sources = list(final_context_sources or freeze_final_context_sources(documents, retrieval_channel="answer_context"))
    grounded_sources = _grounded_sources_for_answer(context_sources, answer_text, max_sources=1)
    if grounded_sources:
        source = dict(grounded_sources[0])
        document_name = str(source.get("source_name") or source.get("document_name") or "").strip()
        page = source.get("page_number") if source.get("page_number") is not None else source.get("page")
        source["document_name"] = document_name
        source["document"] = source.get("document") or document_name
        source["page"] = page
        source["line"] = source.get("line") or _format_source_line(document_name, page)
        return source

    for raw_line in fallback_lines or ():
        cleaned_line = " ".join(str(raw_line or "").split()).strip()
        if not cleaned_line:
            continue
        match = re.match(r"^(?P<document_name>.+?)\s*-\s*Page\s*(?P<page>\d+)\s*$", cleaned_line, flags=re.IGNORECASE)
        if match:
            return {
                "document_name": match.group("document_name").strip(),
                "page": int(match.group("page")),
                "line": cleaned_line,
            }

    return None


def format_answer_sources(documents, answer_text: str, *, max_sources: int = 4) -> str:
    top_source = top_source_for_answer(documents, answer_text)
    if not top_source:
        return ""
    return "Source:\n" + str(top_source.get("line") or "").strip()


def format_answer_source_lines(documents, answer_text: str, *, max_sources: int = 4) -> str:
    source_block = format_answer_sources(documents, answer_text, max_sources=max_sources)
    if source_block.startswith("Source:"):
        return source_block.split(":", 1)[1].strip()
    return source_block.strip()


def structured_sources_for_answer(documents, answer_text: str, *, max_sources: int = 4, final_context_sources=None) -> list[dict[str, object]]:
    retrieval_candidates = list(final_context_sources or freeze_final_context_sources(documents, retrieval_channel="answer_context"))
    final_display_citations = _grounded_sources_for_answer(
        retrieval_candidates,
        answer_text,
        max_sources=min(max_sources, 1),
    )
    return final_display_citations


def format_final_response_payload(rendered_answer: str, docs, *, final_context_sources=None) -> dict[str, object]:
    direct_answer = normalized_response_answer(rendered_answer or RETRIEVAL_EMPTY_MESSAGE)
    if direct_answer == NOT_FOUND_IN_DOCUMENT_MESSAGE:
        return empty_answer_payload(direct_answer)

    retrieval_candidates = list(final_context_sources or freeze_final_context_sources(docs, retrieval_channel="answer_context"))
    displayed_sources = structured_sources_for_answer(
        docs,
        direct_answer,
        final_context_sources=retrieval_candidates,
    )
    validated_sources, source_validation_passed = validate_displayed_sources(
        retrieval_candidates,
        displayed_sources,
        question=direct_answer,
        max_sources=1,
    )
    sources = validated_sources if source_validation_passed else displayed_sources
    primary_source = sources[0] if sources else None
    if not primary_source or primary_source.get("page") is None:
        return empty_answer_payload(NOT_FOUND_IN_DOCUMENT_MESSAGE)

    return {
        "answer": direct_answer,
        "source": primary_source or normalized_source_payload(),
        "sources": sources,
        "citations": sources,
    }


def build_frontend_answer_payload(rendered_answer: str, docs, *, final_context_sources=None) -> dict[str, object]:
    return format_final_response_payload(rendered_answer, docs, final_context_sources=final_context_sources)


def _answer_sentences_supported(answer_text: str, question: str, context: str) -> bool:
    sentences = [
        " ".join(sentence.split()).strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(answer_text or ""))
        if " ".join(sentence.split()).strip()
        and not _LIST_MARKER_ONLY_RE.fullmatch(" ".join(sentence.split()).strip())
    ]
    if not sentences:
        return False
    return all(answer_supported_by_context(sentence, question, context) for sentence in sentences)


def _contains_inference_language(answer_text: str) -> bool:
    normalized_answer = " ".join(str(answer_text or "").split()).strip().lower()
    return any(marker in normalized_answer for marker in _INFERENCE_MARKERS)


def finalize_question_body(
    raw_answer_text: str,
    docs,
    question: str,
    compressed_context: str,
    *,
    index: int,
    total_questions: int,
    source_lines: list[str] | None = None,
    timed_out: bool = False,
    llm_error: Exception | None = None,
) -> tuple[str, str, str]:
    normalized_answer = str(raw_answer_text or "").strip()
    relevant_context_available = _documents_have_relevant_context(question, compressed_context, docs)
    llm_answer_supported = bool(
        normalized_answer
        and not is_not_found_answer(normalized_answer)
        and not _contains_inference_language(normalized_answer)
        and not _answer_denies_covered_intent(normalized_answer, question, docs)
        and answer_supported_by_context(normalized_answer, question, compressed_context)
        and _answer_sentences_supported(normalized_answer, question, compressed_context)
    )

    if normalized_answer and is_not_found_answer(normalized_answer) and not relevant_context_available:
        final_answer_text = "Not found in document."
        answer_reason = "llm-not-found"
        final_answer_source = "llm_not_found"
    elif llm_answer_supported:
        final_answer_text = normalized_answer
        answer_reason = "grounded-answer"
        final_answer_source = "llm_supported"
    else:
        allow_chunk_fallback = bool(relevant_context_available or not normalized_answer)
        fallback_answer_text, fallback_source = grounded_answer_from_context(
            question,
            compressed_context,
            docs,
            allow_chunk_fallback=allow_chunk_fallback,
        )

        if query_needs_numeric_answer(question) and fallback_source == "numeric_consensus":
            final_answer_text = fallback_answer_text
            answer_reason = "numeric-consensus-grounded"
            final_answer_source = fallback_source
        elif fallback_source in {"extractive_context", "document_coverage"}:
            final_answer_text = fallback_answer_text
            answer_reason = "document-coverage-grounded" if fallback_source == "document_coverage" else "extractive-context-grounded"
            final_answer_source = fallback_source
        elif fallback_source == "chunk_fallback" and allow_chunk_fallback and fallback_answer_text:
            final_answer_text = fallback_answer_text
            answer_reason = "context-grounded-fallback" if not is_not_found_answer(normalized_answer) else "llm-not-found-recovered"
            final_answer_source = fallback_source
        elif normalized_answer and is_not_found_answer(normalized_answer):
            final_answer_text = "Not found in document."
            answer_reason = "llm-not-found"
            final_answer_source = "llm_not_found"
        elif llm_error and not normalized_answer:
            final_answer_text = RETRIEVAL_EMPTY_MESSAGE
            answer_reason = "llm-error-generation-aborted"
            final_answer_source = "llm_unavailable"
        elif normalized_answer:
            if relevant_context_available and fallback_answer_text:
                final_answer_text = fallback_answer_text
                answer_reason = "ungrounded-llm-recovered"
                final_answer_source = fallback_source or "chunk_fallback"
            else:
                final_answer_text = RETRIEVAL_EMPTY_MESSAGE
                answer_reason = "ungrounded-llm-suppressed"
                final_answer_source = "grounded_empty"
        else:
            final_answer_text = RETRIEVAL_EMPTY_MESSAGE if not docs else strip_answer_prefix(fallback_answer_from_context(docs))
            answer_reason = "context-grounded-fallback"
            final_answer_source = "chunk_fallback" if docs else "no_context"

    if timed_out:
        answer_reason = f"{answer_reason}-partial-timeout"

    if final_answer_source == "document_coverage":
        final_answer_text = str(final_answer_text or "").strip()
    else:
        final_answer_text = normalized_response_answer(final_answer_text or RETRIEVAL_EMPTY_MESSAGE)
    resolved_source_lines = []
    if final_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE:
        resolved_source_lines = [
            " ".join(str(line or "").split()).strip()
            for line in (source_lines or [])
            if " ".join(str(line or "").split()).strip()
        ]
        if not resolved_source_lines:
            resolved_source_lines = source_lines_from_sources(
                freeze_final_context_sources(docs, retrieval_channel="answer_context")
            )
        if not resolved_source_lines:
            final_answer_text = NOT_FOUND_IN_DOCUMENT_MESSAGE

    return (
        format_answer_section(
            question=question,
            answer_text=final_answer_text,
            source_lines=resolved_source_lines,
            index=index,
            total_questions=total_questions,
        ),
        answer_reason,
        final_answer_source,
    )
