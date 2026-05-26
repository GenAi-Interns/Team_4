import time
from functools import lru_cache
from urllib.parse import urlparse

from . import config
from .llm_runtime import LLMUnavailableError, llm_failure_reason, provider_label_from_env
from .logging_utils import log_event

SYSTEM_PROMPT = """You are a grounded policy document QA assistant.

RULES:

* Answer ONLY from the provided context. Do not guess, infer hidden rules, or add unsupported claims.
* Use ONLY policy text that directly answers the user's question.
* Do not merge unrelated leave, security, payroll, travel, or remote-work sections into one answer.
* If the answer exists anywhere in the context, you MUST answer it and MUST NOT say "Not found in document".
* If the context contains partial information, provide the best supported partial answer instead of failing.
* Say "Not found in document" only when the context truly does not contain the answer.
* Prefer a concise grounded response. Provide only dimensions that are directly relevant to the question:
  - The core fact or value
  - Qualifying conditions (e.g. "for permanent employees", "with prior approval")
  - Applicable employee categories or eligibility criteria
  - Inclusions and exclusions (e.g. "excluding public holidays")
  - Calculation rules, carry-forward, or accrual methods if mentioned
  - Effective dates or approval requirements if present
* Do not add surrounding policy context unless it directly qualifies the answer.
* Internally verify that every sentence in the answer is grounded in the context.
* Return only the answer text. Do not add source labels, markdown, or explanations about the context.
"""

template = (
    f"{SYSTEM_PROMPT}\n\n"
    "CONTEXT:\n"
    "{context}\n\n"
    "QUESTION:\n"
    "{question}\n"
)


class _PromptTemplate:
    def __init__(self, raw_template: str):
        self.template = raw_template

    def format(self, **kwargs):
        return self.template.format(**kwargs)


prompt = _PromptTemplate(template)


def format_answer_prompt(context: str, question: str) -> str:
    return prompt.format(context=context, question=question)


_RETRY_BACKOFF_SECONDS = 0.5
_LAST_LLM_STATUS: dict[str, object] | None = None


def _status_code_from_exception(exc: Exception | None) -> int | None:
    for value in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(getattr(exc, "response", None), "status", None),
    ):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _base_url_error(base_url: str) -> str:
    parsed = urlparse(str(base_url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "LLM base URL must be an absolute http(s) URL."
    return ""


def _estimate_tokens(text: str) -> int:
    normalized = str(text or "")
    if not normalized:
        return 0
    return max(1, int((len(normalized) + 3) / 4))


def _normalize_provider(provider: str) -> str:
    normalized = str(provider or "").strip().lower()
    if normalized == "groq":
        return "groq"
    if normalized in {"", "grok", "xai", "x.ai"}:
        return "grok"
    if normalized in {"openrouter", "openai"}:
        return normalized
    return "groq"


def _provider_config() -> dict[str, object]:
    provider = _normalize_provider(config.LLM_PROVIDER or provider_label_from_env())
    timeout_seconds = config.LLM_REQUEST_TIMEOUT_SECONDS
    max_retries = config.LLM_MAX_RETRIES
    model = str(config.LLM_MODEL).strip()
    fallback_model = str(config.LLM_FALLBACK_MODEL).strip()

    if provider == "groq":
        return {
            "provider": "groq",
            "api_key": config.GROQ_API_KEY,
            "base_url": config.GROQ_BASE_URL,
            "model": model,
            "fallback_model": fallback_model,
            "timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
        }

    if provider == "grok":
        return {
            "provider": "grok",
            "api_key": config.GROK_API_KEY,
            "base_url": config.GROK_BASE_URL,
            "model": model,
            "fallback_model": fallback_model,
            "timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
        }

    if provider == "openai":
        return {
            "provider": "openai",
            "api_key": config.OPENAI_API_KEY,
            "base_url": config.OPENAI_BASE_URL,
            "model": model,
            "fallback_model": fallback_model,
            "timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
        }

    return {
        "provider": "openrouter",
        "api_key": config.OPENROUTER_API_KEY,
        "base_url": config.OPENROUTER_BASE_URL,
        "model": model,
        "fallback_model": fallback_model,
        "timeout_seconds": timeout_seconds,
        "max_retries": max_retries,
    }


def _runtime_status_payload(resolved: dict[str, object]) -> dict[str, object]:
    api_key = str(resolved.get("api_key") or "").strip()
    base_url = str(resolved.get("base_url") or "").strip()
    model = str(resolved.get("model") or config.LLM_MODEL).strip()
    base_error = _base_url_error(base_url)
    status: dict[str, object] = {
        "provider": str(resolved.get("provider") or "groq"),
        "model": model,
        "fallback_model": str(resolved.get("fallback_model") or ""),
        "base_url": base_url,
        "configured": bool(api_key and model) and not bool(base_error),
        "status": "configured",
        "connected": False,
        "detail": "",
    }
    if not model:
        status.update({"status": "unavailable", "detail": "LLM model is not configured."})
    elif not api_key:
        status.update({"status": "unavailable", "detail": "LLM API key is not configured."})
    elif base_error:
        status.update({"status": "unavailable", "detail": base_error})
    return status


def _remember_llm_status(status: dict[str, object]) -> dict[str, object]:
    global _LAST_LLM_STATUS
    _LAST_LLM_STATUS = dict(status)
    return dict(status)


def _usage_metadata(raw_response, *, prompt_text: str = "", answer_text: str = "") -> dict[str, object]:
    usage = getattr(raw_response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
    total_tokens = getattr(usage, "total_tokens", None) if usage is not None else None

    metadata = {
        "prompt_token_count": prompt_tokens,
        "candidates_token_count": completion_tokens,
        "total_token_count": total_tokens,
        "estimated_prompt_tokens": _estimate_tokens(prompt_text),
        "estimated_completion_tokens": _estimate_tokens(answer_text),
    }
    if metadata["total_token_count"] is None:
        metadata["estimated_total_tokens"] = metadata["estimated_prompt_tokens"] + metadata["estimated_completion_tokens"]
    return {key: value for key, value in metadata.items() if value is not None}


def _response_answer_text(response) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        return ""

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(getattr(item, "text", "") or ""))
        return "".join(parts).strip()
    return str(content or "").strip()


def _stream_delta_text(chunk) -> str:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""

    delta = getattr(choices[0], "delta", None)
    content = getattr(delta, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(getattr(item, "text", "") or ""))
        return "".join(parts)
    return str(content or "")


def _is_retryable_provider_error(exc: Exception | None) -> bool:
    status_code = _status_code_from_exception(exc)
    if status_code is not None:
        return status_code >= 500

    class_name = exc.__class__.__name__.lower() if exc is not None else ""
    detail = str(exc or "").lower()
    retryable_markers = ("connection", "network", "timeout", "timed out", "temporarily unavailable")
    non_retryable_markers = ("unauthorized", "invalid api key", "incorrect api key", "permission", "insufficient", "quota", "payment")
    if any(marker in detail for marker in non_retryable_markers):
        return False
    return any(marker in class_name or marker in detail for marker in retryable_markers)


def _is_model_unavailable_error(exc: LLMUnavailableError) -> bool:
    if exc.status_code not in {400, 404, 422}:
        return False
    detail = f"{exc.reason} {exc.detail}".lower()
    return "model" in detail and any(marker in detail for marker in ("not found", "unavailable", "invalid", "unsupported", "does not exist"))


def _sleep_before_retry(attempt: int) -> None:
    time.sleep(min(4.0, _RETRY_BACKOFF_SECONDS * (2 ** max(attempt, 0))))


class _LLMResponse:
    """Wraps an OpenAI-compatible chat completion into the interface expected by the pipeline."""

    def __init__(self, text: str, *, raw_response=None, usage_metadata: dict[str, object] | None = None):
        normalized_text = str(text or "").strip()
        self.text = normalized_text
        self.content = normalized_text
        self.raw_response = raw_response
        self.usage_metadata = usage_metadata or {}


class _LLMChunk:
    """Wraps a streamed chunk."""

    def __init__(self, text: str, *, raw_chunk=None):
        normalized_text = str(text or "")
        self.text = normalized_text
        self.content = normalized_text
        self.raw_chunk = raw_chunk


class _OpenAICompatibleLLMClient:
    """OpenAI-compatible LLM client for Grok or another explicitly configured provider."""

    def __init__(
        self,
        client,
        *,
        provider: str,
        base_url: str,
        model: str,
        fallback_model: str = "",
        temperature: float,
        top_p: float,
        max_output_tokens: int,
        max_retries: int,
        timeout_seconds: float,
    ):
        self._client = client
        self._provider = provider
        self._base_url = base_url
        self._model = model
        self._fallback_model = str(fallback_model or "").strip()
        self._active_model = model
        self._temperature = temperature
        self._top_p = top_p
        self._max_output_tokens = max_output_tokens
        self._max_retries = max(int(max_retries), 0)
        self._timeout_seconds = float(timeout_seconds or config.LLM_TIMEOUT_SECONDS)

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._active_model

    @property
    def base_url(self) -> str:
        return self._base_url

    def _coerce_provider_error(self, exc: Exception | None, *, default_reason: str = "provider_error") -> LLMUnavailableError:
        if isinstance(exc, LLMUnavailableError):
            return exc
        status_code = _status_code_from_exception(exc)
        return LLMUnavailableError(
            provider=self._provider,
            reason=llm_failure_reason(exc, status_code=status_code, default=default_reason),
            status_code=status_code,
            detail=str(exc or "")[:300],
        )

    def _completion_kwargs(
        self,
        prompt_text: str,
        *,
        model: str,
        stream: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, object]:
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": self._temperature if temperature is None else float(temperature),
            "top_p": self._top_p,
            "max_tokens": int(max_tokens if max_tokens is not None else self._max_output_tokens),
            "stream": bool(stream),
        }

    def _create_completion(
        self,
        prompt_text: str,
        *,
        model: str,
        stream: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ):
        last_error = None
        for attempt in range(self._max_retries + 1):
            try:
                return self._client.chat.completions.create(
                    **self._completion_kwargs(
                        prompt_text,
                        model=model,
                        stream=stream,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                )
            except Exception as exc:
                last_error = exc
                status_code = _status_code_from_exception(exc)
                reason = llm_failure_reason(exc, status_code=status_code, default="provider_error")
                if reason == "timeout":
                    log_event(
                        "LLM_TIMEOUT",
                        provider=self._provider,
                        model=model,
                        timeout_seconds=self._timeout_seconds,
                    )
                if attempt < self._max_retries and _is_retryable_provider_error(exc):
                    log_event(
                        "LLM_RETRY",
                        provider=self._provider,
                        model=model,
                        attempt=attempt + 1,
                        max_retries=self._max_retries,
                        reason=reason,
                        status_code=status_code,
                    )
                    _sleep_before_retry(attempt)
                    continue
                raise self._coerce_provider_error(last_error) from exc

        raise self._coerce_provider_error(last_error or RuntimeError("LLM request failed."))

    def _candidate_models(self) -> list[str]:
        models = [str(self._active_model or self._model).strip() or self._model]
        if self._fallback_model and self._fallback_model not in models:
            models.append(self._fallback_model)
        return models

    def _with_model_fallback(self, operation):
        models = self._candidate_models()
        first_error: LLMUnavailableError | None = None
        for index, model in enumerate(models):
            try:
                result = operation(model)
                self._active_model = model
                return result
            except LLMUnavailableError as exc:
                if first_error is None:
                    first_error = exc
                if index == 0 and len(models) > 1 and _is_model_unavailable_error(exc):
                    log_event(
                        "LLM_MODEL_FALLBACK",
                        provider=self._provider,
                        primary_model=model,
                        fallback_model=models[1],
                        reason=exc.reason,
                        status_code=exc.status_code,
                        detail=exc.detail,
                    )
                    continue
                raise
        raise first_error or LLMUnavailableError(provider=self._provider)

    def _invoke_model(
        self,
        prompt_text: str,
        *,
        model: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> _LLMResponse:
        started = time.perf_counter()
        response = self._create_completion(
            prompt_text,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        answer_text = _response_answer_text(response)
        if not answer_text:
            log_event(
                "LLM_EMPTY_RESPONSE",
                provider=self._provider,
                model=model,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            raise LLMUnavailableError(
                provider=self._provider,
                reason="empty_response",
                detail="Provider returned an empty completion.",
            )

        usage_metadata = _usage_metadata(response, prompt_text=prompt_text, answer_text=answer_text)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        log_event(
            "LLM_RESPONSE_RECEIVED",
            provider=self._provider,
            model=model,
            elapsed_ms=elapsed_ms,
            output_chars=len(answer_text),
        )
        log_event(
            "LLM_TOKEN_USAGE",
            provider=self._provider,
            model=model,
            **usage_metadata,
        )
        return _LLMResponse(answer_text, raw_response=response, usage_metadata=usage_metadata)

    def invoke(self, prompt_text: str):
        return self._with_model_fallback(lambda model: self._invoke_model(prompt_text, model=model))

    def validate(self) -> _LLMResponse:
        return self._with_model_fallback(
            lambda model: self._invoke_model(
                "Return OK.",
                model=model,
                max_tokens=config.LLM_HEALTH_MAX_TOKENS,
                temperature=0.0,
            )
        )

    def _collect_stream_model(self, prompt_text: str, *, model: str) -> list[_LLMChunk]:
        started = time.perf_counter()
        log_event(
            "LLM_STREAM_STARTED",
            provider=self._provider,
            model=model,
            timeout_seconds=self._timeout_seconds,
        )

        last_error = None
        for attempt in range(self._max_retries + 1):
            attempt_chunks: list[_LLMChunk] = []
            try:
                stream = self._client.chat.completions.create(
                    **self._completion_kwargs(prompt_text, model=model, stream=True)
                )
                for chunk in stream:
                    chunk_text = _stream_delta_text(chunk)
                    if chunk_text:
                        attempt_chunks.append(_LLMChunk(chunk_text, raw_chunk=chunk))
                if not attempt_chunks:
                    log_event(
                        "LLM_EMPTY_RESPONSE",
                        provider=self._provider,
                        model=model,
                        mode="stream",
                        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                    )
                    raise LLMUnavailableError(
                        provider=self._provider,
                        reason="empty_response",
                        detail="Provider returned an empty streaming completion.",
                    )
                log_event(
                    "LLM_RESPONSE_RECEIVED",
                    provider=self._provider,
                    model=model,
                    mode="stream",
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                    chunks=len(attempt_chunks),
                    output_chars=sum(len(chunk.text) for chunk in attempt_chunks),
                )
                log_event(
                    "LLM_TOKEN_USAGE",
                    provider=self._provider,
                    model=model,
                    estimated_prompt_tokens=_estimate_tokens(prompt_text),
                    estimated_completion_tokens=_estimate_tokens("".join(chunk.text for chunk in attempt_chunks)),
                )
                return attempt_chunks
            except LLMUnavailableError:
                log_event(
                    "LLM_STREAM_ABORTED",
                    provider=self._provider,
                    model=model,
                    reason="empty_response",
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                )
                raise
            except Exception as exc:
                last_error = exc
                status_code = _status_code_from_exception(exc)
                reason = llm_failure_reason(exc, status_code=status_code, default="provider_error")
                if reason == "timeout":
                    log_event(
                        "LLM_TIMEOUT",
                        provider=self._provider,
                        model=model,
                        mode="stream",
                        timeout_seconds=self._timeout_seconds,
                    )
                if attempt_chunks:
                    unavailable = LLMUnavailableError(
                        provider=self._provider,
                        reason="stream_interrupted",
                        status_code=status_code,
                        detail=str(exc)[:300],
                    )
                    log_event(
                        "LLM_STREAM_ABORTED",
                        provider=self._provider,
                        model=model,
                        reason=unavailable.reason,
                        status_code=unavailable.status_code,
                        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                    )
                    raise unavailable from exc
                if attempt < self._max_retries and _is_retryable_provider_error(exc):
                    log_event(
                        "LLM_RETRY",
                        provider=self._provider,
                        model=model,
                        mode="stream",
                        attempt=attempt + 1,
                        max_retries=self._max_retries,
                        reason=reason,
                        status_code=status_code,
                    )
                    _sleep_before_retry(attempt)
                    continue
                unavailable = self._coerce_provider_error(last_error)
                log_event(
                    "LLM_STREAM_ABORTED",
                    provider=self._provider,
                    model=model,
                    reason=unavailable.reason,
                    status_code=unavailable.status_code,
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                )
                raise unavailable from exc

        raise self._coerce_provider_error(last_error or RuntimeError("LLM streaming failed."))

    def stream(self, prompt_text: str):
        chunks = self._with_model_fallback(lambda model: self._collect_stream_model(prompt_text, model=model))
        for chunk in chunks:
            yield chunk


def _build_openai_client(*, api_key: str, base_url: str, timeout_seconds: float):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMUnavailableError(
            provider=provider_label_from_env(),
            reason="dependency_missing",
            detail="OpenAI client dependency is missing. Install openai.",
        ) from exc

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=0,
    )


def llm_runtime_status(*, remote_check: bool = False) -> dict[str, object]:
    resolved = _provider_config()
    status = _runtime_status_payload(resolved)
    if not status["configured"]:
        if remote_check:
            log_event(
                "LLM_PROVIDER_FAILED",
                provider=status["provider"],
                model=status["model"],
                reason="configuration_error",
                detail=status["detail"],
            )
        return _remember_llm_status(status)

    if not remote_check:
        if _LAST_LLM_STATUS and _LAST_LLM_STATUS.get("provider") == status["provider"] and _LAST_LLM_STATUS.get("base_url") == status["base_url"]:
            cached_status = dict(_LAST_LLM_STATUS)
            cached_status.setdefault("model", status["model"])
            cached_status.setdefault("fallback_model", status.get("fallback_model") or "")
            return cached_status
        status.update({"status": "configured", "connected": True})
        return status

    try:
        health_timeout = config.LLM_HEALTH_TIMEOUT_SECONDS
        client = _build_openai_client(
            api_key=str(resolved["api_key"]),
            base_url=str(resolved["base_url"]),
            timeout_seconds=health_timeout,
        )
        llm = _OpenAICompatibleLLMClient(
            client,
            provider=str(resolved["provider"]),
            base_url=str(resolved["base_url"]),
            model=str(resolved["model"]),
            fallback_model=str(resolved.get("fallback_model") or ""),
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=config.LLM_HEALTH_MAX_TOKENS,
            max_retries=max(int(resolved.get("max_retries") or 0), 0),
            timeout_seconds=health_timeout,
        )
        started = time.perf_counter()
        llm.validate()
        status.update(
            {
                "status": "connected",
                "connected": True,
                "model": llm.model,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        )
        log_event(
            "LLM_PROVIDER_READY",
            provider=status["provider"],
            model=status["model"],
            fallback_model=status.get("fallback_model") or "",
            base_url=status["base_url"],
            latency_ms=status["latency_ms"],
        )
    except Exception as exc:
        unavailable = exc if isinstance(exc, LLMUnavailableError) else LLMUnavailableError(
            provider=str(resolved["provider"]),
            reason=llm_failure_reason(exc, status_code=_status_code_from_exception(exc), default="provider_error"),
            status_code=_status_code_from_exception(exc),
            detail=str(exc)[:300],
        )
        status.update(
            {
                "status": "unavailable",
                "connected": False,
                "detail": unavailable.detail,
                "reason": unavailable.reason,
            }
        )
        log_event(
            "LLM_PROVIDER_FAILED",
            provider=unavailable.provider,
            model=status["model"],
            reason=unavailable.reason,
            status_code=unavailable.status_code,
            detail=unavailable.detail,
        )
    return _remember_llm_status(status)


@lru_cache(maxsize=1)
def get_llm():
    resolved = _provider_config()
    status = _runtime_status_payload(resolved)
    if not status["configured"]:
        log_event(
            "LLM_PROVIDER_FAILED",
            provider=status["provider"],
            model=status["model"],
            reason="configuration_error",
            detail=status["detail"],
        )
        raise LLMUnavailableError(
            provider=str(status["provider"]),
            reason="configuration_error",
            detail=str(status["detail"] or "Language model is not configured."),
        )

    try:
        client = _build_openai_client(
            api_key=str(resolved["api_key"]),
            base_url=str(resolved["base_url"]),
            timeout_seconds=float(resolved["timeout_seconds"]),
        )
        llm = _OpenAICompatibleLLMClient(
            client,
            provider=str(resolved["provider"]),
            base_url=str(resolved["base_url"]),
            model=str(resolved["model"]),
            fallback_model=str(resolved.get("fallback_model") or ""),
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            max_retries=max(int(resolved["max_retries"]), 0),
            timeout_seconds=float(resolved["timeout_seconds"]),
        )
        log_event(
            "LLM_PROVIDER_READY",
            provider=llm.provider,
            model=llm.model,
            fallback_model=str(resolved.get("fallback_model") or ""),
            base_url=llm.base_url,
            timeout_seconds=float(resolved["timeout_seconds"]),
            max_retries=max(int(resolved["max_retries"]), 0),
        )
        return llm
    except Exception as exc:
        unavailable = exc if isinstance(exc, LLMUnavailableError) else LLMUnavailableError(
            provider=str(resolved["provider"]),
            reason=llm_failure_reason(exc, status_code=_status_code_from_exception(exc), default="provider_error"),
            status_code=_status_code_from_exception(exc),
            detail=str(exc)[:300],
        )
        log_event(
            "LLM_PROVIDER_FAILED",
            provider=unavailable.provider,
            model=str(resolved["model"]),
            reason=unavailable.reason,
            status_code=unavailable.status_code,
            detail=unavailable.detail,
        )
        raise unavailable from exc
