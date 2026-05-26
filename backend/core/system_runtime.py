from __future__ import annotations

import logging
import threading
import time

from sqlalchemy import inspect, text

from backend.config import POLICYGPT_OFFLINE_MODE, SUPABASE_SYNC_ENABLED
from backend.db import Base, engine, ensure_policy_documents_schema
from backend.runtime_diagnostics import update_startup_services
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import has_pending_documents, list_documents_for_processing
from backend.services.document_status import (
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_FAILED_TEMP,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
)
from backend.services.supabase_storage import supabase_runtime_status

from .documents import is_document_job_running, start_document_reindex_job
from .indexing_queue import disable_queue_processing, enable_queue_processing, start_queue_worker
from .query_activity import (
    query_active_count,
    query_pause_reason,
    query_pause_sleep_seconds,
    query_traffic_active,
)
from .rag import (
    VECTOR_COLLECTION_NAME,
    _validate_vector_integrity,
    embedding_model_name,
    get_vector_db,
    log_event,
    logger as rag_logger,
)
from .system_sync import (
    get_last_document_sync_report,
    mark_document_sync_scheduled,
    synchronize_document_services,
)

logger = logging.getLogger(__name__)

SYSTEM_TABLES = ("users", "chat_history", "policy_documents")
_MAINTENANCE_LOCK = threading.RLock()
_MAINTENANCE_STARTED = False
_STARTUP_LOCK = threading.RLock()
_STARTUP_COMPLETED = False
_STARTUP_STATUS = {}
_SYNC_INTERVAL_SECONDS = 300
_INITIAL_BACKGROUND_SYNC_DELAY_SECONDS = 2.0
_ORPHAN_CLEANUP_INTERVAL_SECONDS = max(_SYNC_INTERVAL_SECONDS, 1800)
_LAST_ORPHAN_CLEANUP_AT = 0.0
_RETRY_LIMIT = 3


def is_application_ready() -> bool:
    return bool(_STARTUP_STATUS.get("app_ready"))


def clean_orphan_embeddings(*, force: bool = False):
    global _LAST_ORPHAN_CLEANUP_AT
    if query_traffic_active():
        log_event(
            "ORPHAN_CLEANUP_PAUSED",
            reason=query_pause_reason() or "query_active",
            active_queries=query_active_count(),
        )
        return ()

    now = time.monotonic()
    if not force and _LAST_ORPHAN_CLEANUP_AT:
        if (now - _LAST_ORPHAN_CLEANUP_AT) < _ORPHAN_CLEANUP_INTERVAL_SECONDS:
            return ()

    started = time.perf_counter()
    active_ids = _validate_vector_integrity(cleanup_terminal_statuses=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    _LAST_ORPHAN_CLEANUP_AT = time.monotonic()
    log_event("orphan_embedding_cleaner", active_count=len(active_ids or ()), elapsed_ms=elapsed_ms)
    return active_ids


def retry_failed_indexing_documents(
    *,
    limit: int | None = None,
    min_age_seconds: float = 60.0,
    source: str = "background_retry",
):
    statuses_to_retry = [DOCUMENT_STATUS_FAILED, DOCUMENT_STATUS_FAILED_TEMP, DOCUMENT_STATUS_INDEXING]
    retry_documents = list_documents_for_processing(statuses=statuses_to_retry)
    queued_ids = []
    cutoff_seconds = time.time() - float(min_age_seconds)
    effective_limit = _RETRY_LIMIT if limit is None else int(limit)

    for document in retry_documents:
        if effective_limit is not None and len(queued_ids) >= effective_limit:
            break
        if is_document_job_running(document.id):
            continue

        last_processed = getattr(document, "last_processed", None)
        if last_processed is not None and min_age_seconds > 0:
            try:
                if last_processed.timestamp() >= cutoff_seconds:
                    continue
            except Exception:
                pass

        try:
            start_document_reindex_job(
                int(document.id),
                user_id=int(document.uploaded_by or 0),
                request_id=None,
                source=source,
            )
            queued_ids.append(int(document.id))
        except Exception:
            logger.warning("Could not retry indexing for document %s", document.id, exc_info=True)

    log_event("failed_indexing_retry", count=len(queued_ids), document_ids=queued_ids, source=source)
    return queued_ids


def validate_metadata_consistency():
    from backend.db import SessionLocal
    from backend.models import Document

    updated_rows = 0
    with SessionLocal() as session:
        documents = session.query(Document).all()
        for document in documents:
            normalized_status = normalize_document_status(document.embedding_status)
            if document.embedding_status != normalized_status:
                document.embedding_status = normalized_status
                updated_rows += 1
            if not document.original_filename:
                document.original_filename = document.filename or ""
                updated_rows += 1
            if not document.vector_collection:
                document.vector_collection = VECTOR_COLLECTION_NAME
                updated_rows += 1
            if document.chunk_count is None or int(document.chunk_count or 0) < 0:
                document.chunk_count = 0
                updated_rows += 1
            if not getattr(document, "storage_path", None):
                document.storage_path = document.filename or document.local_source_path or ""
                updated_rows += 1
            if not getattr(document, "scope", None):
                document.scope = "company" if str(document.document_type or "").strip().lower() == "policy" else "personal"
                updated_rows += 1
            if not getattr(document, "bucket_type", None):
                document.bucket_type = document.scope
                updated_rows += 1
            if not getattr(document, "embedding_version", None):
                document.embedding_version = document.embedding_model or embedding_model_name()
                updated_rows += 1
        if updated_rows:
            session.commit()

    if updated_rows:
        from .system_sync import _invalidate_runtime_state

        _invalidate_runtime_state()

    log_event("metadata_validator", updated_rows=updated_rows)
    return updated_rows


def validate_system(*, load_embeddings: bool = True) -> dict:
    status = {
        "database": {
            "status": "unavailable",
            "tables_ready": False,
            "missing_tables": [],
        },
        "vector_db": {
            "status": "unavailable",
            "collection": VECTOR_COLLECTION_NAME,
            "detail": "",
        },
        "embeddings": {
            "status": "pending",
            "model_name": embedding_model_name(),
            "detail": "",
        },
        "supabase": supabase_runtime_status(force_refresh=False),
        "llm": {
            "status": "pending",
            "provider": "",
            "model": "",
            "connected": False,
        },
        "offline_mode": bool(POLICYGPT_OFFLINE_MODE),
        "supabase_sync_enabled": bool(SUPABASE_SYNC_ENABLED),
        "startup": dict(_STARTUP_STATUS),
    }

    try:
        inspector = inspect(engine)
        missing_tables = [table for table in SYSTEM_TABLES if not inspector.has_table(table)]
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        status["database"] = {
            "status": "connected",
            "tables_ready": not missing_tables,
            "missing_tables": missing_tables,
        }
    except Exception as exc:
        status["database"] = {
            "status": "unavailable",
            "tables_ready": False,
            "missing_tables": list(status["database"]["missing_tables"]),
            "detail": str(exc)[:200],
        }

    try:
        vector_db = get_vector_db()
        vector_db.get_collection(VECTOR_COLLECTION_NAME)
        status["vector_db"] = {
            "status": "connected",
            "collection": VECTOR_COLLECTION_NAME,
        }
    except Exception as exc:
        status["vector_db"] = {
            "status": "unavailable",
            "collection": VECTOR_COLLECTION_NAME,
            "detail": str(exc)[:200],
        }

    try:
        from backend.rag.vector_store import embedding_runtime_status, get_embeddings

        if load_embeddings:
            get_embeddings()
        status["embeddings"] = embedding_runtime_status()
    except Exception as exc:
        status["embeddings"] = {
            "status": "unavailable",
            "model_name": embedding_model_name(),
            "detail": str(exc)[:200],
        }

    try:
        from backend.rag.rag_prompts import llm_runtime_status

        status["llm"] = llm_runtime_status(remote_check=False)
    except Exception as exc:
        status["llm"] = {
            "status": "unavailable",
            "provider": "",
            "model": "",
            "connected": False,
            "detail": str(exc)[:200],
        }

    return status


def _supabase_ready_from_status(status: dict | None) -> bool:
    if not SUPABASE_SYNC_ENABLED or POLICYGPT_OFFLINE_MODE:
        return True
    normalized_status = str((status or {}).get("status") or "").strip().lower()
    return normalized_status == "connected"


def _publish_runtime_services(startup_status: dict | None = None) -> dict:
    global _STARTUP_STATUS

    merged_status = dict(_STARTUP_STATUS)
    if startup_status:
        merged_status.update(dict(startup_status))

    validation = validate_system(load_embeddings=False)
    supabase_status = validation["supabase"]
    document_sync_report = merged_status.get("sync_report") or get_last_document_sync_report()
    merged_status["supabase_ready"] = _supabase_ready_from_status(supabase_status)
    merged_status["sync_report"] = document_sync_report

    infrastructure_status = {
        "status": "ready" if merged_status.get("app_ready") else "starting",
        "app_ready": bool(merged_status.get("app_ready")),
        "mysql_ready": bool(merged_status.get("mysql_ready") or merged_status.get("db_ready")),
        "qdrant_ready": bool(merged_status.get("qdrant_ready") or merged_status.get("vector_ready")),
        "supabase_ready": bool(merged_status.get("supabase_ready")),
        "embedding_ready": bool(merged_status.get("embedding_ready")),
        "reranker_ready": bool(merged_status.get("reranker_ready")),
        "llm_ready": bool(merged_status.get("llm_ready") or (validation.get("llm") or {}).get("connected")),
        "sync_ready": bool(merged_status.get("sync_ready")),
        "maintenance_started": bool(merged_status.get("maintenance_started")),
        "degraded": bool(merged_status.get("degraded")),
        "sync_generation_id": int((document_sync_report or {}).get("generation_id") or 0),
    }

    update_startup_services(
        {
            "database": validation["database"],
            "vector_db": validation["vector_db"],
            "embeddings": validation["embeddings"],
            "llm": validation["llm"],
            "supabase": supabase_status,
            "document_sync": document_sync_report,
            "queue": {
                "status": "ready" if merged_status.get("queue_worker_ready") else "starting",
                "worker_ready": bool(merged_status.get("queue_worker_ready")),
                "processing_enabled": bool(merged_status.get("queue_processing_enabled")),
                "queued_document_count": int(merged_status.get("queued_document_count") or 0),
            },
            "application": {
                "status": "ready" if merged_status.get("app_ready") else "starting",
            },
            "infrastructure": infrastructure_status,
        }
    )

    _STARTUP_STATUS = dict(merged_status)
    return dict(merged_status)


def _background_maintenance_loop(*, initial_delay_seconds: float = 0.0):
    if initial_delay_seconds > 0:
        time.sleep(initial_delay_seconds)

    while True:
        cycle_started = time.perf_counter()
        try:
            if query_traffic_active():
                sleep_s = query_pause_sleep_seconds()
                log_event(
                    "BACKGROUND_MAINTENANCE_PAUSED",
                    reason=query_pause_reason() or "query_active",
                    sleep_s=sleep_s,
                    active_queries=query_active_count(),
                )
                time.sleep(sleep_s)
                continue

            try:
                from backend.services.supabase_storage import validate_supabase_connection

                validate_supabase_connection(force_refresh=True)
            except Exception:
                logger.debug("Background Supabase validation failed.", exc_info=True)

            sync_report = synchronize_document_services()
            queued = retry_failed_indexing_documents(source="background_retry")
            _publish_runtime_services(
                {
                    "sync_report": sync_report,
                    "sync_ready": bool((sync_report or {}).get("completed")),
                    "queued_document_count": len(queued),
                    "maintenance_started": True,
                    "degraded": bool((sync_report or {}).get("degraded")),
                }
            )
            log_event(
                "background_maintenance_cycle",
                elapsed_ms=round((time.perf_counter() - cycle_started) * 1000, 2),
                sync_status=(sync_report or {}).get("status"),
                queued_document_count=len(queued),
            )
        except Exception:
            rag_logger.exception("Background maintenance cycle failed.")
        time.sleep(_SYNC_INTERVAL_SECONDS)


def start_background_maintenance_jobs(*, initial_delay_seconds: float = 0.0):
    global _MAINTENANCE_STARTED
    with _MAINTENANCE_LOCK:
        if _MAINTENANCE_STARTED:
            return False
        thread = threading.Thread(
            target=_background_maintenance_loop,
            kwargs={"initial_delay_seconds": float(initial_delay_seconds or 0.0)},
            daemon=True,
            name="document-maintenance",
        )
        thread.start()
        _MAINTENANCE_STARTED = True
        return True


def warm_runtime_dependencies():
    global _STARTUP_COMPLETED, _STARTUP_STATUS

    with _STARTUP_LOCK:
        if _STARTUP_COMPLETED:
            return dict(_STARTUP_STATUS)

        startup_status = {
            "db_ready": False,
            "mysql_ready": False,
            "vector_ready": False,
            "qdrant_ready": False,
            "embedding_ready": False,
            "reranker_ready": False,
            "llm_ready": False,
            "supabase_ready": False,
            "sync_ready": False,
            "sync_report": mark_document_sync_scheduled(reason="background_maintenance_pending"),
            "queue_worker_ready": False,
            "queue_processing_enabled": False,
            "queued_document_count": 0,
            "snapshots_ready": False,
            "app_ready": False,
            "maintenance_started": False,
            "degraded": False,
        }

        disable_queue_processing()
        try:
            try:
                ensure_policy_documents_schema()
                Base.metadata.create_all(bind=engine)
                refresh_document_runtime_cache()
                startup_status["db_ready"] = True
                startup_status["mysql_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: DB initialization failed.", exc_info=True)
                startup_status["degraded"] = True

            try:
                from backend.rag.qdrant_resilience import get_qdrant_resilience

                get_qdrant_resilience().initialize_collection()
                get_vector_db()
                startup_status["vector_ready"] = True
                startup_status["qdrant_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: Qdrant initialization failed.", exc_info=True)
                startup_status["degraded"] = True

            try:
                from backend.rag.vector_store import get_embeddings

                get_embeddings()
                startup_status["embedding_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: embedding model load failed.", exc_info=True)
                startup_status["degraded"] = True

            try:
                from backend.rag.reranking import get_candidate_reranker

                reranker_status = get_candidate_reranker().warm_load()
                startup_status["reranker_ready"] = bool(reranker_status.get("model_loaded"))
                if not startup_status["reranker_ready"]:
                    raise RuntimeError(str(reranker_status.get("failure_reason") or "reranker did not load"))
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: reranker load failed.", exc_info=True)
                startup_status["reranker_ready"] = False
                startup_status["degraded"] = True

            try:
                from backend.rag.rag_prompts import llm_runtime_status

                llm_status = llm_runtime_status(remote_check=True)
                startup_status["llm_ready"] = bool(llm_status.get("connected"))
                if not startup_status["llm_ready"]:
                    startup_status["degraded"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: LLM provider validation failed.", exc_info=True)
                startup_status["llm_ready"] = False
                startup_status["degraded"] = True

            startup_status["app_ready"] = bool(
                startup_status["mysql_ready"]
                and startup_status["qdrant_ready"]
                and startup_status["embedding_ready"]
                and startup_status.get("reranker_ready")
            )
            startup_status = _publish_runtime_services(startup_status)
            log_event(
                "STARTUP_PHASE_READY",
                phase="phase_1",
                mysql_ready=startup_status["mysql_ready"],
                qdrant_ready=startup_status["qdrant_ready"],
                embedding_ready=startup_status["embedding_ready"],
                llm_ready=startup_status["llm_ready"],
                app_ready=startup_status["app_ready"],
            )
            try:
                start_queue_worker()
                startup_status["queue_worker_ready"] = True
                if startup_status["app_ready"]:
                    enable_queue_processing()
                    startup_status["queue_processing_enabled"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: queue worker startup failed.", exc_info=True)
                startup_status["degraded"] = True

            startup_status["maintenance_started"] = bool(
                start_background_maintenance_jobs(initial_delay_seconds=_INITIAL_BACKGROUND_SYNC_DELAY_SECONDS)
            ) or bool(_MAINTENANCE_STARTED)
            startup_status = _publish_runtime_services(startup_status)
            validation = validate_system(load_embeddings=False)
            log_event("system_validation", **validation)
            log_event(
                "STARTUP_PHASE_BACKGROUND_SCHEDULED",
                phase="phase_2",
                pending_documents=bool(has_pending_documents()) if startup_status["mysql_ready"] else False,
                sync_report=startup_status.get("sync_report"),
            )
            log_event(
                "runtime_warmup_ready",
                mode="lightweight",
                queued_document_count=startup_status["queued_document_count"],
                queue_worker_ready=startup_status["queue_worker_ready"],
                queue_processing_enabled=startup_status["queue_processing_enabled"],
                maintenance_started=startup_status["maintenance_started"],
            )

            _STARTUP_STATUS = dict(startup_status)
            _STARTUP_COMPLETED = True
            return dict(startup_status)
        except Exception:
            rag_logger.exception("Runtime warmup failed.")
            raise
