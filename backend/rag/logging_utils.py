import json
import logging
import os
import hashlib
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config

logger = logging.getLogger("backend.core.rag")
_REQUEST_CONTEXT: ContextVar[dict[str, object]] = ContextVar("policygpt_request_context", default={})
_INTERNAL_CONTEXT_KEYS = {
    "executed_pipeline_stages",
    "filter_payload_cache",
    "normalized_query_cache",
    "retrieval_results_by_query_hash",
}
_PIPELINE_STAGE_EVENTS = {"PIPELINE_STAGE", "RETRIEVAL_PIPELINE_STAGE"}


def _query_hash(value: str) -> str:
    normalized = " ".join(str(value or "").split()).strip().lower()
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def set_request_context(**payload) -> dict[str, object]:
    current = dict(_REQUEST_CONTEXT.get() or {})
    for key, value in payload.items():
        if value is None:
            continue
        current[str(key)] = value
    _REQUEST_CONTEXT.set(current)
    return current


def get_request_context() -> dict[str, object]:
    return dict(_REQUEST_CONTEXT.get() or {})


def _public_context(payload: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in dict(payload or {}).items()
        if key not in _INTERNAL_CONTEXT_KEYS
    }


def _context_payload(payload: dict | None = None) -> dict[str, object]:
    merged = _public_context(get_request_context())
    payload = dict(payload or {})
    merged.update({key: value for key, value in payload.items() if value is not None})
    if not merged.get("query_hash") and merged.get("question"):
        merged["query_hash"] = _query_hash(str(merged.get("question") or ""))
    for key in ("request_id", "user_id", "document_id", "query_hash"):
        merged.setdefault(key, "")
    return merged


def _duplicate_pipeline_stage(event: str, payload: dict | None) -> tuple[bool, dict[str, object]]:
    if event not in _PIPELINE_STAGE_EVENTS:
        return False, {}

    raw_payload = dict(payload or {})
    stage_name = str(raw_payload.get("stage_name") or raw_payload.get("stage") or "").strip()
    if not stage_name:
        return False, {}

    request_context = get_request_context()
    request_id = str(raw_payload.get("request_id") or request_context.get("request_id") or "").strip()
    query_hash = str(raw_payload.get("query_hash") or request_context.get("query_hash") or "").strip()
    if not query_hash:
        query_hash = _query_hash(str(raw_payload.get("question") or request_context.get("question") or ""))
    if not request_id and not query_hash:
        return False, {}

    executed_stages = request_context.get("executed_pipeline_stages")
    if not isinstance(executed_stages, set):
        executed_stages = set()
        set_request_context(executed_pipeline_stages=executed_stages)

    stage_key = (request_id, query_hash, stage_name)
    if stage_key in executed_stages:
        return True, {
            "stage_name": stage_name,
            "request_id": request_id,
            "query_hash": query_hash,
        }

    executed_stages.add(stage_key)
    return False, {}


class _WindowsSafeRotatingFileHandler(RotatingFileHandler):
    def doRollover(self):
        try:
            super().doRollover()
        except PermissionError:
            pass
        except OSError as exc:
            if getattr(exc, "winerror", None) not in {32, 33}:
                raise

    def rotate(self, source, dest):
        try:
            if os.path.exists(dest):
                os.remove(dest)
            os.rename(source, dest)
        except PermissionError:
            pass
        except OSError as exc:
            if getattr(exc, "winerror", None) not in {32, 33}:
                raise


def _infer_logger_category(logger_name: str, level_name: str) -> str:
    normalized = str(logger_name or "").lower()

    if normalized.startswith("backend.app") or normalized.startswith("backend.startup") or "system_runtime" in normalized:
        return "startup"
    if "system_sync" in normalized or "supabase" in normalized:
        return "sync"
    if "vector" in normalized or "qdrant" in normalized:
        return "vector"
    if "embedding" in normalized or "rerank" in normalized or "rag_metrics" in normalized:
        return "embeddings"
    if normalized.startswith("backend.routes") or normalized.startswith("uvicorn.access"):
        return "api"
    if level_name in {"ERROR", "CRITICAL"}:
        return "errors"
    if level_name == "WARNING":
        return "warnings"
    return "startup"


def _infer_event_category(event: str) -> str:
    normalized = str(event or "").lower()
    if any(token in normalized for token in ("qdrant", "vector", "retrieval", "pipeline")):
        return "vector"
    if any(token in normalized for token in ("embedding", "rerank", "cross_encoder", "llm")):
        return "embeddings"
    if any(token in normalized for token in ("supabase", "sync", "queue", "document_storage")):
        return "sync"
    if any(token in normalized for token in ("request", "auth", "voice", "upload", "query")):
        return "api"
    return "startup"


class _StructuredLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        category = getattr(record, "category", None)
        if not category:
            category = _infer_logger_category(record.name, record.levelname)
        record.category = category
        record.event = getattr(record, "event", "")
        return True


class _StructuredLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        context = _context_payload()
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "category": getattr(record, "category", _infer_logger_category(record.name, record.levelname)),
            "logger": record.name,
            "event": getattr(record, "event", ""),
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", context.get("request_id", "")),
            "user_id": getattr(record, "user_id", context.get("user_id", "")),
            "document_id": getattr(record, "document_id", context.get("document_id", "")),
            "query_hash": getattr(record, "query_hash", context.get("query_hash", "")),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True, default=str)


def _configure_handler(handler: logging.Handler, formatter: logging.Formatter, log_filter: logging.Filter) -> None:
    if not getattr(handler, "_policygpt_structured", False):
        handler.addFilter(log_filter)
        handler.setFormatter(formatter)
        handler._policygpt_structured = True


def configure_rag_logging():
    root_logger = logging.getLogger()
    log_level_name = str(os.getenv("LOG_LEVEL", "INFO")).strip().upper() or "INFO"
    log_level = getattr(logging, log_level_name, logging.INFO)
    root_logger.setLevel(log_level)

    formatter = _StructuredLogFormatter()
    log_filter = _StructuredLogFilter()

    if not root_logger.handlers:
        root_logger.addHandler(logging.StreamHandler())

    for handler in root_logger.handlers:
        _configure_handler(handler, formatter, log_filter)

    if not any(
        isinstance(handler, RotatingFileHandler)
        and Path(getattr(handler, "baseFilename", "")).name == config.RAG_LOG_PATH.name
        for handler in root_logger.handlers
    ):
        file_handler = _WindowsSafeRotatingFileHandler(
            config.RAG_LOG_PATH,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
            delay=True,
        )
        file_handler.setLevel(log_level)
        _configure_handler(file_handler, formatter, log_filter)
        root_logger.addHandler(file_handler)

    logging.getLogger("watchfiles.main").setLevel(logging.WARNING)
    logging.getLogger("watchfiles.watcher").setLevel(logging.WARNING)


def log_event(event: str, **payload):
    is_duplicate_stage, duplicate_payload = _duplicate_pipeline_stage(event, payload)
    if is_duplicate_stage:
        _ = duplicate_payload
        return

    payload = _context_payload(payload)
    logger.info(
        "%s | %s",
        event,
        json.dumps(payload, default=str),
        extra={
            "category": _infer_event_category(event),
            "event": event,
            "request_id": payload.get("request_id", ""),
            "user_id": payload.get("user_id", ""),
            "document_id": payload.get("document_id", ""),
            "query_hash": payload.get("query_hash", ""),
        },
    )


def log_pipeline_trace(stage: str, *, input_count: int, output_count: int, **payload):
    drop_point = bool(int(input_count) > 0 and int(output_count) == 0)
    payload.setdefault("elapsed_ms", 0)
    if "drop_reason" not in payload and "removed_reason" in payload:
        payload["drop_reason"] = payload.get("removed_reason")
    log_event(
        "PIPELINE_STAGE",
        stage=str(stage),
        stage_name=str(stage),
        input_count=int(input_count),
        output_count=int(output_count),
        drop_point=drop_point,
        **payload,
    )
    if config.DEBUG_PIPELINE_TRACE:
        log_event(
            "PIPELINE_TRACE",
            stage=str(stage),
            stage_name=str(stage),
            input_count=int(input_count),
            output_count=int(output_count),
            drop_point=drop_point,
            **payload,
        )
    return drop_point
