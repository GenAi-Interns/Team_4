import time
import math
from contextvars import copy_context
from concurrent.futures import Executor

from .query_processing import build_query_profile
from .logging_utils import log_event, log_pipeline_trace
from .scoring import keyword_overlap_score, normalized_source_name


def _source_label(document) -> dict[str, object]:
    metadata = dict(getattr(document, "metadata", {}) or {})
    source_name = metadata.get("source_name") or metadata.get("source") or "Unknown source"
    page = metadata.get("page")
    source_page = page + 1 if isinstance(page, int) else metadata.get("page_number")
    page_label = str(source_page or "unknown")
    document_id = str(metadata.get("document_id") or "").strip()
    return {
        "source_name": str(source_name).strip() or "Unknown source",
        "page_label": page_label,
        "document_id": document_id,
        "chunk_id": str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
        "source_id": f"{document_id}:{source_page}" if document_id else "",
        "storage_path": str(metadata.get("storage_path") or metadata.get("source") or "").strip(),
        "matched_intents": list(metadata.get("matched_intents") or []),
        "confidence": metadata.get("confidence") or metadata.get("final_document_score") or metadata.get("final_score"),
        "coverage_summary": metadata.get("coverage_summary") or "",
        "page_references": list(metadata.get("page_references") or ([] if source_page is None else [source_page])),
    }


def _chunk_sources(documents):
    chunk_sources = []
    for index, document in enumerate(documents or [], start=1):
        metadata = dict(getattr(document, "metadata", {}) or {})
        label = _source_label(document)
        chunk_sources.append(
            {
                **label,
                "index": index,
                "document": document,
                "metadata": metadata,
            }
        )
    return chunk_sources


def _safe_float(value) -> float:
    try:
        numeric = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _document_group_rank(document, profile) -> tuple[float, float]:
    metadata = getattr(document, "metadata", {}) or {}
    rerank_score = metadata.get("final_score", metadata.get("selection_score", metadata.get("rerank_score", metadata.get("cross_encoder_score"))))
    score = metadata.get("score", metadata.get("final_score", metadata.get("combined_relevance", metadata.get("cross_encoder_score", 0.0))))
    lexical_score = keyword_overlap_score(profile, document)
    return (
        _safe_float(rerank_score) if rerank_score is not None else -1.0,
        max(_safe_float(score), float(lexical_score)),
    )


def resolve_question_sources(question: str, documents, *, max_sources: int | None = None) -> dict[str, object]:
    started = time.perf_counter()
    del question
    input_documents = list(documents or [])
    ordered_chunks = _chunk_sources(input_documents)
    if max_sources is None:
        selected_chunks = ordered_chunks
    else:
        selected_chunks = ordered_chunks[: max(0, int(max_sources))]
    lines = [
        f"{chunk['source_name']} - Page {chunk['page_label']}"
        for chunk in selected_chunks
    ]
    drop_reasons = []
    if len(lines) < len(input_documents):
        drop_reasons.append("max_sources_limit" if max_sources is not None else "metadata_resolution_failed")
        log_event(
            "SOURCE_RESOLVE_DROPPED_CHUNKS",
            input_count=len(input_documents),
            output_count=len(lines),
            drop_reasons=drop_reasons,
            max_sources=max_sources,
        )
    log_pipeline_trace(
        stage="source_resolve",
        input_count=len(input_documents),
        output_count=len(lines),
        drop_reason=",".join(drop_reasons),
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
    )

    return {
        "lines": lines,
        "chunks": [
            {
                "document_id": chunk["document_id"],
                "source_id": chunk["source_id"],
                "chunk_id": chunk["chunk_id"],
                "source_name": chunk["source_name"],
                "storage_path": chunk["storage_path"],
                "page_label": chunk["page_label"],
                "matched_intents": chunk.get("matched_intents") or [],
                "confidence": chunk.get("confidence"),
                "coverage_summary": chunk.get("coverage_summary") or "",
                "page_references": chunk.get("page_references") or [],
            }
            for chunk in selected_chunks
        ],
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def resolve_question_sources_async(question: str, documents, *, executor: Executor):
    context = copy_context()
    return executor.submit(context.run, resolve_question_sources, question, documents)
