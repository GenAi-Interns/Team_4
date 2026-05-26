from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from backend.core import configure_rag_logging
from backend.core.document_lifecycle import delete_expired_personal_documents
from backend.core.system_runtime import warm_runtime_dependencies
from backend.runtime_diagnostics import (
    build_startup_report,
    log_startup_report,
    set_startup_report,
    update_startup_services,
)
from backend.rag.logging_utils import log_event
from backend.rag.reranking import get_candidate_reranker, get_reranker_status
from backend.services.supabase_storage import supabase_runtime_status

logger = logging.getLogger(__name__)

_STARTUP_LOCK = threading.RLock()
_STARTUP_COMPLETED = False


def initialize_application_runtime() -> dict:
    global _STARTUP_COMPLETED

    configure_rag_logging()
    report = set_startup_report(build_startup_report())
    log_startup_report(report)

    with _STARTUP_LOCK:
        if _STARTUP_COMPLETED:
            return report

        try:
            warm_runtime_dependencies()
        except Exception as exc:
            logger.warning("startup_warmup_warning | detail=%s", exc)
        try:
            reranker = get_candidate_reranker()
            reranker_status = reranker.warm_load()
            update_startup_services({"reranker": reranker_status})
            log_event(
                "RERANKER_STARTUP_STATUS",
                status=str(reranker_status.get("status") or "unknown"),
                model_loaded=bool(reranker_status.get("model_loaded")),
                load_source=str(reranker_status.get("load_source") or ""),
                fallback_active=bool(reranker_status.get("fallback_active")),
                failure_reason=str(reranker_status.get("failure_reason") or "")[:200],
            )
        except Exception as exc:
            raise RuntimeError(f"Reranker failed to load: {exc}") from exc
        try:
            storage_status = supabase_runtime_status(force_refresh=False)
            backend_name = str(storage_status.get("storage_backend") or "local").strip() or "local"
            connected = bool(storage_status.get("supabase_connected"))
            status_value = "connected" if backend_name == "supabase" and connected else str(storage_status.get("status") or "local")
            log_event(
                "STORAGE_BACKEND",
                backend=backend_name,
                status=status_value,
                supabase_connected=connected,
                reason=str(storage_status.get("detail") or ""),
            )
        except Exception as exc:
            log_event("STORAGE_BACKEND", backend="local", status="unknown", reason=str(exc)[:200])
        try:
            cleanup_result = delete_expired_personal_documents()
            log_event(
                "PERSONAL_DOCUMENT_RETENTION_JOB",
                deleted_count=len(cleanup_result.get("deleted") or []),
                retention_days=cleanup_result.get("retention_days"),
            )
        except Exception as exc:
            log_event("PERSONAL_DOCUMENT_RETENTION_JOB", status="failed", detail=str(exc)[:200])

        _STARTUP_COMPLETED = True
        return report


@asynccontextmanager
async def application_lifespan(_app):
    startup_status = initialize_application_runtime()
    try:
        from backend.core.system_runtime import is_application_ready

        _app.state.ready = is_application_ready()
    except Exception:
        _app.state.ready = False
    yield
