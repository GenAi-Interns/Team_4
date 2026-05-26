import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass

from . import config
from .logging_utils import log_event
from .source_provenance import assign_final_context_provenance, provenance_id_for_document

MAX_LLM_CHUNKS = 3
MAX_CONTEXT_CHARS = 12000
TOKEN_ESTIMATE_DIVISOR = 4


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM provider cannot produce a real answer."""

    def __init__(
        self,
        message: str = "LLM provider unavailable",
        *,
        provider: str = "groq",
        reason: str = "provider_error",
        status_code: int | None = None,
        detail: str = "",
    ):
        super().__init__(message)
        self.provider = str(provider or "groq").strip() or "groq"
        self.reason = str(reason or "provider_error").strip() or "provider_error"
        self.status_code = status_code
        self.detail = str(detail or "").strip()

    def as_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "success": False,
            "error": "LLM provider unavailable",
            "provider": self.provider,
            "reason": self.reason,
        }
        if self.status_code is not None:
            payload["status_code"] = self.status_code
        if self.detail:
            payload["detail"] = self.detail[:300]
        return payload


def provider_label_from_env() -> str:
    provider = str(config.LLM_PROVIDER_ENV or "").strip().lower()
    if provider == "groq":
        return "groq"
    if provider in {"xai", "x.ai"}:
        return "grok"
    if provider:
        return provider
    if str(config.GROQ_API_KEY or "").strip():
        return "groq"
    if str(config.GROK_API_KEY or "").strip():
        return "grok"
    if str(config.OPENROUTER_API_KEY or "").strip():
        return "openrouter"
    return "groq"


def _status_code_from_exception(exc: Exception | None) -> int | None:
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(getattr(exc, "response", None), "status", None),
    ):
        try:
            if candidate is not None:
                return int(candidate)
        except (TypeError, ValueError):
            continue
    return None


def llm_failure_reason(exc: Exception | None = None, *, status_code: int | None = None, default: str = "provider_error") -> str:
    code = status_code if status_code is not None else _status_code_from_exception(exc)
    detail = str(exc or "").lower()
    if code == 402 or "insufficient" in detail or "credit" in detail or "quota" in detail:
        return "insufficient_credits"
    if code in {401, 403} or "unauthorized" in detail or "forbidden" in detail or "invalid api key" in detail or "incorrect api key" in detail:
        return "authentication_failed"
    if code == 429 or "rate limit" in detail:
        return "rate_limited"
    if code is not None and code >= 500:
        return "provider_error"
    if "timeout" in detail or "timed out" in detail:
        return "timeout"
    if "empty" in detail:
        return "empty_response"
    return default


def coerce_llm_unavailable(exc: Exception | None, *, provider: str = "", reason: str = "") -> LLMUnavailableError:
    if isinstance(exc, LLMUnavailableError):
        return exc
    status_code = _status_code_from_exception(exc)
    return LLMUnavailableError(
        provider=provider or provider_label_from_env(),
        reason=reason or llm_failure_reason(exc, status_code=status_code),
        status_code=status_code,
        detail=str(exc or "")[:300],
    )


@dataclass
class LLMInputAudit:
    question: str
    documents: list[object]
    chunks: list[dict[str, object]]
    context: str
    total_chars: int
    estimated_tokens: float
    trimmed: bool = False


@dataclass
class LLMGenerationResult:
    text: str
    elapsed_ms: float
    timed_out: bool = False
    error: Exception | None = None
    usage_metadata: dict[str, object] | None = None


def _document_name(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or metadata.get("source")
        or "Unknown source"
    ).strip()


def _document_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("document_id") or "").strip()


def _chunk_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip()


def _provenance_id(document, *, index: int) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("provenance_id") or provenance_id_for_document(document, index=index, retrieval_channel="llm_context"))


def _retrieval_channel(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    channel = str(metadata.get("retrieval_channel") or "").strip()
    if channel:
        return channel
    channels = [str(item or "").strip() for item in (metadata.get("retrieval_channels") or ()) if str(item or "").strip()]
    return ",".join(channels) if channels else "llm_context"


def _page_label(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    page = metadata.get("page")
    if isinstance(page, int):
        return str(page + 1)
    return "unknown"


def _document_score(document) -> float:
    metadata = getattr(document, "metadata", {}) or {}
    for key in (
        "score",
        "final_score",
        "final_context_score",
        "combined_score",
        "selection_score",
        "rerank_score",
        "hybrid_score",
        "similarity",
    ):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _document_text(document) -> str:
    return str(getattr(document, "page_content", "") or "").strip()


def _safe_debug_print(value="") -> None:
    text_value = str(value or "")
    try:
        print(text_value)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe_text = text_value.encode(encoding, errors="backslashreplace").decode(encoding, errors="ignore")
        print(safe_text)


def build_llm_input_audit(
    question: str,
    documents,
    *,
    fallback_context: str = "",
    max_chunks: int = MAX_LLM_CHUNKS,
    max_context_chars: int = MAX_CONTEXT_CHARS,
) -> LLMInputAudit:
    ranked_documents = sorted(
        list(enumerate(documents or [])),
        key=lambda item: (-_document_score(item[1]), item[0]),
    )
    selected_documents = assign_final_context_provenance(
        [document for _, document in ranked_documents[:max_chunks]],
        retrieval_channel="llm_context",
    )

    chunks = []
    total_chars = 0

    _safe_debug_print("====== LLM INPUT DEBUG ======")
    _safe_debug_print(f"Question: {question}")
    _safe_debug_print(f"Total chunks: {len(selected_documents)}")

    for index, document in enumerate(selected_documents, start=1):
        chunk_text = _document_text(document)
        chunk_len = len(chunk_text)
        total_chars += chunk_len
        chunk = {
            "provenance_id": _provenance_id(document, index=index),
            "document_id": _document_id(document),
            "document_name": _document_name(document),
            "page": _page_label(document),
            "chunk_id": _chunk_id(document),
            "retrieval_channel": _retrieval_channel(document),
            "score": round(_document_score(document), 4),
            "text": chunk_text,
        }
        chunks.append(chunk)

        _safe_debug_print(f"Chunk {index}:")
        _safe_debug_print(f"Doc: {chunk['document_id']}")
        _safe_debug_print(f"Page: {chunk['page']}")
        _safe_debug_print(f"Length: {chunk_len}")

    _safe_debug_print(f"TOTAL CONTEXT LENGTH: {total_chars}")

    estimated_tokens = round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2)
    _safe_debug_print(f"Estimated tokens: {estimated_tokens}")

    context = "".join(
        "\n"
        f"[Document: {chunk['document_name']} | Page: {chunk['page']} | Provenance: {chunk['provenance_id']}]\n"
        f"Document ID: {chunk['document_id']}\n"
        f"Chunk ID: {chunk['chunk_id']}\n"
        f"Retrieval Channel: {chunk['retrieval_channel']}\n"
        f"{chunk['text']}\n"
        for chunk in chunks
        if str(chunk.get("text") or "").strip()
    ).strip()

    if not context:
        fallback_text = str(fallback_context or "").strip()
        total_chars = len(fallback_text)
        estimated_tokens = round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2)
        context = fallback_text

    trimmed = len(context) > max_context_chars
    if trimmed:
        context = context[:max_context_chars].rstrip()

    _safe_debug_print("EXACT CONTEXT SENT TO LLM:")
    _safe_debug_print(context)
    if trimmed:
        _safe_debug_print(f"CONTEXT TRIMMED TO: {len(context)}")

    return LLMInputAudit(
        question=str(question or "").strip(),
        documents=selected_documents,
        chunks=chunks,
        context=context,
        total_chars=total_chars,
        estimated_tokens=estimated_tokens,
        trimmed=trimmed,
    )


def _response_text(response) -> str:
    if response is None:
        return ""

    for attribute in ("text", "content"):
        value = getattr(response, attribute, None)
        if isinstance(value, str):
            return value.strip()

    raw_response = getattr(response, "raw_response", None)
    raw_text = getattr(raw_response, "text", None)
    if isinstance(raw_text, str):
        return raw_text.strip()

    return str(response or "").strip()


def _usage_metadata(response) -> dict[str, object] | None:
    if response is None:
        return None

    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        raw_response = getattr(response, "raw_response", None)
        usage = getattr(raw_response, "usage_metadata", None)
    if usage is None:
        return None

    if isinstance(usage, dict):
        return usage

    normalized_usage = {}
    for key in ("prompt_token_count", "candidates_token_count", "total_token_count"):
        value = getattr(usage, key, None)
        if value is not None:
            normalized_usage[key] = value
    return normalized_usage or {"raw": str(usage)}


def generate_llm_answer(
    llm,
    prompt: str,
    *,
    timeout_seconds: float,
) -> LLMGenerationResult:
    started = time.perf_counter()
    timed_out = False
    error = None
    response = None
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(llm.invoke, prompt)

    try:
        response = future.result(timeout=timeout_seconds)
    except FutureTimeoutError:
        timed_out = True
        future.cancel()
    except Exception as exc:
        error = exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    provider = str(getattr(llm, "provider", "") or getattr(llm, "_provider", "") or provider_label_from_env()).strip()

    if timed_out:
        unavailable = LLMUnavailableError(
            provider=provider,
            reason="timeout",
            detail=f"LLM invocation timed out after {timeout_seconds} seconds.",
        )
        log_event(
            "LLM_TIMEOUT",
            provider=unavailable.provider,
            timeout_seconds=timeout_seconds,
            detail=unavailable.detail,
        )
        log_event(
            "LLM_PROVIDER_FAILED",
            provider=unavailable.provider,
            reason=unavailable.reason,
            status_code=unavailable.status_code,
            detail=unavailable.detail,
        )
        log_event("GENERATION_ABORTED", provider=unavailable.provider, reason=unavailable.reason)
        raise unavailable

    if error is not None:
        unavailable = coerce_llm_unavailable(error, provider=provider)
        log_event(
            "LLM_PROVIDER_FAILED",
            provider=unavailable.provider,
            reason=unavailable.reason,
            status_code=unavailable.status_code,
            detail=unavailable.detail,
        )
        log_event("GENERATION_ABORTED", provider=unavailable.provider, reason=unavailable.reason)
        raise unavailable

    answer_text = _response_text(response)
    usage_metadata = _usage_metadata(response)

    if not answer_text:
        unavailable = LLMUnavailableError(
            provider=provider,
            reason="empty_response",
            detail="Provider returned an empty completion.",
        )
        log_event(
            "LLM_EMPTY_RESPONSE",
            provider=unavailable.provider,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        log_event("GENERATION_ABORTED", provider=unavailable.provider, reason=unavailable.reason)
        raise unavailable

    _safe_debug_print("====== LLM OUTPUT ======")
    _safe_debug_print(answer_text)
    if usage_metadata:
        _safe_debug_print("====== LLM TOKEN USAGE ======")
        _safe_debug_print(usage_metadata)
        log_event(
            "LLM_TOKEN_USAGE",
            provider=provider,
            **usage_metadata,
        )

    return LLMGenerationResult(
        text=answer_text,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        timed_out=timed_out,
        error=error,
        usage_metadata=usage_metadata,
    )


def stream_text_tokens(text: str, *, target_chunk_size: int = 32):
    if not text:
        return

    tokens = re.findall(r"\S+\s*", str(text))
    if not tokens:
        return

    current_chunk = []
    current_length = 0

    for token in tokens:
        token_length = len(token)
        if current_chunk and current_length + token_length > target_chunk_size:
            yield "".join(current_chunk)
            current_chunk = [token]
            current_length = token_length
            continue

        current_chunk.append(token)
        current_length += token_length

    if current_chunk:
        yield "".join(current_chunk)
