import hashlib
import logging
import re
import threading
import time
from collections import defaultdict
from pathlib import Path

from backend.config import LOCAL_MIGRATION_SOURCE, POLICYGPT_OFFLINE_MODE, SUPABASE_SYNC_ENABLED
from backend.db import SessionLocal
from backend.models import Document
from backend.services.document_ingestion_runtime import (
    log_ingestion_trace,
    named_database_lock,
    new_ingestion_request_id,
)
from backend.services.document_loader import cleanup_file
from backend.services.document_runtime_cache import invalidate_document_runtime_cache, refresh_document_runtime_cache
from backend.services.document_service import update_document_record, upsert_document
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_DELETED,
    DOCUMENT_STATUS_DELETING,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
)
from backend.services.embedding_sync_service import canonical_chunk_metadata, compute_checksum, current_embedding_version
from backend.services.storage_adapter import delete_document_asset
from backend.services.storage_sync_service import compute_storage_fingerprint
from backend.services.supabase_storage import (
    SupabaseStorageError,
    _fallback_public_url,
    download_pdf_bytes,
    get_cached_pdf_list,
    has_cached_pdf_list,
    refresh_pdf_list_cache,
    supabase_runtime_status,
)
from backend.services.vector_context import sync_document_contexts, unregister_document_context

from .documents import delete_document_vectors, is_document_job_running, start_document_reindex_job
from .query_activity import query_active_count, query_pause_reason, query_traffic_active
from .rag import VECTOR_COLLECTION_NAME, bump_vector_cache_version, get_policy_chunks, invalidate_vector_integrity_cache, log_event
from backend.rag.normalization import normalize_document_id
from backend.rag.vector_adapter import CANONICAL_PAYLOAD_FIELDS, CANONICAL_TEXT_FIELD, LEGACY_PAYLOAD_ALIASES

logger = logging.getLogger(__name__)
_SYNC_REPORT_LOCK = threading.RLock()
_LAST_SYNC_REPORT: dict[str, object] = {}
_SYNC_GENERATION = 0
_NORMALIZED_POLICY_FILENAME_RE = re.compile(r"^\d{13}_")
_RECONCILED_HASHES_LOCK = threading.RLock()
_RECONCILED_HASHES: set[str] = set()


def _empty_sync_report() -> dict[str, object]:
    return {
        "status": "pending",
        "mode": "full",
        "generation_id": 0,
        "supabase_files": 0,
        "local_seed_files": 0,
        "mysql_documents": 0,
        "qdrant_documents": 0,
        "missing_registry_rows": 0,
        "queued_reindex": 0,
        "orphan_vectors_removed": 0,
        "duplicate_vectors_removed": 0,
        "stale_documents_fixed": 0,
        "stale_queue_jobs_repaired": 0,
        "metadata_repairs": 0,
        "supabase_status": {},
        "detail": "",
        "degraded": False,
        "completed": False,
    }


def _next_sync_generation_id() -> int:
    global _SYNC_GENERATION
    with _SYNC_REPORT_LOCK:
        _SYNC_GENERATION += 1
        return _SYNC_GENERATION


def set_last_document_sync_report(report: dict[str, object]) -> dict[str, object]:
    normalized_report = _empty_sync_report()
    normalized_report.update(dict(report or {}))
    with _SYNC_REPORT_LOCK:
        _LAST_SYNC_REPORT.clear()
        _LAST_SYNC_REPORT.update(normalized_report)
        return dict(_LAST_SYNC_REPORT)


def get_last_document_sync_report() -> dict[str, object]:
    with _SYNC_REPORT_LOCK:
        if not _LAST_SYNC_REPORT:
            return _empty_sync_report()
        return dict(_LAST_SYNC_REPORT)


def mark_document_sync_scheduled(*, reason: str = "background_sync_pending", mode: str = "background") -> dict[str, object]:
    report = _empty_sync_report()
    report.update(
        {
            "status": "scheduled",
            "mode": str(mode or "background").strip() or "background",
            "generation_id": _next_sync_generation_id(),
            "detail": str(reason or "background_sync_pending").strip() or "background_sync_pending",
            "supabase_status": supabase_runtime_status(force_refresh=False),
            "completed": False,
        }
    )
    return set_last_document_sync_report(report)


def _storage_item_path(item) -> str:
    if isinstance(item, dict):
        candidate = item.get("path") or item.get("name") or item.get("filename") or item.get("Key") or ""
    else:
        candidate = getattr(item, "path", None) or getattr(item, "name", None) or str(item or "")
    return str(candidate or "").strip().replace("\\", "/")


def _policy_original_filename(name: str) -> str:
    storage_name = Path(str(name or "")).name.strip()
    if not storage_name:
        return ""
    return _NORMALIZED_POLICY_FILENAME_RE.sub("", storage_name)


def _normalized_storage_path_for_document(document) -> str:
    return str(
        getattr(document, "storage_path", None)
        or getattr(document, "filename", None)
        or getattr(document, "local_source_path", None)
        or ""
    ).strip().replace("\\", "/")


def _document_indexes(documents) -> dict[str, dict[str, Document]]:
    indexes = {
        "by_filename": {},
        "by_storage_path": {},
        "by_original_filename": {},
        "by_normalized_original_filename": {},
        "by_document_hash": {},
        "by_storage_fingerprint": {},
    }

    for document in documents or []:
        filename = str(document.filename or "").strip()
        storage_path = _normalized_storage_path_for_document(document)
        original_filename = str(document.original_filename or "").strip()
        normalized_original_filename = _policy_original_filename(original_filename or filename)
        document_hash = str(getattr(document, "document_hash", None) or "").strip()
        storage_fingerprint = str(getattr(document, "storage_fingerprint", None) or "").strip()

        if filename:
            indexes["by_filename"][filename] = document
        if storage_path:
            indexes["by_storage_path"][storage_path] = document
        if original_filename:
            indexes["by_original_filename"][original_filename] = document
        if normalized_original_filename:
            indexes["by_normalized_original_filename"].setdefault(normalized_original_filename, document)
        if document_hash:
            indexes["by_document_hash"].setdefault(document_hash, document)
        if storage_fingerprint:
            indexes["by_storage_fingerprint"].setdefault(storage_fingerprint, document)

    return indexes


def _update_document_indexes(indexes: dict[str, dict[str, Document]], document: Document | None) -> None:
    if document is None:
        return

    for mapping in indexes.values():
        stale_keys = [key for key, existing in mapping.items() if getattr(existing, "id", None) == getattr(document, "id", None)]
        for key in stale_keys:
            mapping.pop(key, None)

    filename = str(document.filename or "").strip()
    storage_path = _normalized_storage_path_for_document(document)
    original_filename = str(document.original_filename or "").strip()
    normalized_original_filename = _policy_original_filename(original_filename or filename)
    document_hash = str(getattr(document, "document_hash", None) or "").strip()
    storage_fingerprint = str(getattr(document, "storage_fingerprint", None) or "").strip()

    if filename:
        indexes["by_filename"][filename] = document
    if storage_path:
        indexes["by_storage_path"][storage_path] = document
    if original_filename:
        indexes["by_original_filename"][original_filename] = document
    if normalized_original_filename:
        indexes["by_normalized_original_filename"][normalized_original_filename] = document
    if document_hash:
        indexes["by_document_hash"][document_hash] = document
    if storage_fingerprint:
        indexes["by_storage_fingerprint"][storage_fingerprint] = document


def _match_existing_document(
    indexes: dict[str, dict[str, Document]],
    *,
    filename: str,
    storage_path: str,
    original_filename: str,
    document_hash: str,
    storage_fingerprint: str,
) -> Document | None:
    normalized_original_filename = _policy_original_filename(original_filename or filename)
    for mapping_name, key in (
        ("by_filename", filename),
        ("by_storage_path", storage_path),
        ("by_storage_fingerprint", storage_fingerprint),
        ("by_document_hash", document_hash),
        ("by_original_filename", original_filename),
        ("by_normalized_original_filename", normalized_original_filename),
    ):
        normalized_key = str(key or "").strip()
        if normalized_key and normalized_key in indexes[mapping_name]:
            return indexes[mapping_name][normalized_key]
    return None


def _canonical_document_payload(document) -> dict[str, object]:
    base_payload = canonical_chunk_metadata(document_record=document)
    scope = str(getattr(document, "scope", None) or "company").strip().lower() or "company"
    visibility = "company" if scope == "company" else "private"
    document_type = str(
        getattr(document, "document_type", None)
        or ("policy" if scope == "company" else "user_upload")
    ).strip().lower()
    if document_type not in {"policy", "user_upload"}:
        document_type = "policy" if scope == "company" else "user_upload"
    uploaded_by = str(getattr(document, "uploaded_by", None) or "").strip()
    owner_user_id = str(getattr(document, "owner_user_id", None) or getattr(document, "uploaded_by", None) or "").strip()
    owner_id = str(owner_user_id or uploaded_by or "0").strip()

    base_payload.update(
        {
            "scope": scope,
            "visibility": visibility,
            "bucket_type": str(getattr(document, "bucket_type", None) or scope).strip().lower() or scope,
            "document_type": document_type,
            "owner_id": owner_id,
            "uploaded_by": uploaded_by or owner_id,
            "owner_user_id": owner_user_id or owner_id,
        }
    )
    base_payload.pop("page_number", None)
    base_payload.pop("chunk_index", None)
    return base_payload


def _vector_signature_for_point(point_id: str, payload: dict[str, object]) -> str:
    chunk_id = str((payload or {}).get("chunk_id") or "").strip()
    if chunk_id:
        return f"chunk:{chunk_id}"

    chunk_index = (payload or {}).get("chunk_index")
    try:
        return f"index:{int(chunk_index)}"
    except (TypeError, ValueError):
        pass

    page_number = (payload or {}).get("page_number")
    text = str((payload or {}).get("text") or "").strip()
    text_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16] if text else ""
    return f"fallback:{page_number}:{text_hash}:{str(point_id or '').strip()}"


def _scan_vector_documents() -> dict[str, object]:
    from backend.rag.qdrant_resilience import get_qdrant_resilience

    states: dict[str, dict[str, object]] = {}
    malformed_point_ids: list[str] = []
    next_offset = None
    seen_offsets = set()

    try:
        resilience = get_qdrant_resilience()
        while True:
            points, next_offset = resilience.scroll(
                offset=next_offset,
                limit=500,
                with_vectors=False,
            )
            if not points:
                break

            for point in points:
                point_id = str(getattr(point, "id", "") or "").strip()
                payload = dict(getattr(point, "payload", None) or {})
                document_id = normalize_document_id(payload.get("document_id"))
                if not document_id:
                    malformed_point_ids.append(point_id)
                    continue

                state = states.setdefault(
                    document_id,
                    {
                        "point_ids": [],
                        "payloads": [],
                        "duplicate_point_ids": set(),
                        "legacy_alias_point_ids": set(),
                        "legacy_alias_keys": set(),
                        "invalid_payload": False,
                        "invalid_point_ids": [],
                        "missing_text": False,
                        "signature_groups": defaultdict(list),
                    },
                )
                state["point_ids"].append(point_id)
                state["payloads"].append(payload)
                if not str(payload.get("text") or "").strip():
                    state["missing_text"] = True
                legacy_keys = {str(key) for key in payload if str(key) in LEGACY_PAYLOAD_ALIASES}
                if legacy_keys:
                    state["legacy_alias_point_ids"].add(point_id)
                    state["legacy_alias_keys"].update(legacy_keys)
                for required_field in (*CANONICAL_PAYLOAD_FIELDS, CANONICAL_TEXT_FIELD):
                    value = payload.get(required_field)
                    if value is None or (isinstance(value, str) and not value.strip()):
                        if required_field in {"page_number", "chunk_index", CANONICAL_TEXT_FIELD}:
                            state["invalid_payload"] = True
                            state["invalid_point_ids"].append(point_id)
                        break
                state["signature_groups"][_vector_signature_for_point(point_id, payload)].append(point_id)

            if next_offset is None:
                break
            next_offset_key = repr(next_offset)
            if next_offset_key in seen_offsets:
                log_event(
                    "VECTOR_SCAN_CURSOR_STALLED",
                    next_offset=next_offset_key,
                    scanned_documents=len(states),
                )
                break
            seen_offsets.add(next_offset_key)

        for state in states.values():
            duplicate_ids = set()
            for point_ids in state["signature_groups"].values():
                if len(point_ids) > 1:
                    duplicate_ids.update(point_ids[1:])
            state["duplicate_point_ids"] = duplicate_ids
            state["unique_point_ids"] = [
                point_id for point_id in state["point_ids"] if point_id not in duplicate_ids
            ]
            state["count"] = len(state["unique_point_ids"])
            state.pop("signature_groups", None)
    except Exception:
        logger.warning("Could not scan Qdrant vector metadata during startup sync.", exc_info=True)
        return {
            "documents": {},
            "malformed_point_ids": [],
            "scan_ready": False,
        }

    return {
        "documents": states,
        "malformed_point_ids": malformed_point_ids,
        "scan_ready": True,
    }


def _vector_payload_mismatch(point_payload: dict[str, object], expected_payload: dict[str, object]) -> bool:
    for field in (
        "document_id",
        "tenant_id",
        "scope",
        "visibility",
        "bucket_type",
        "document_type",
        "owner_id",
        "owner_user_id",
        "uploaded_by",
        "source_name",
        "original_filename",
        "storage_path",
        "embedding_version",
        "created_at",
    ):
        if str(point_payload.get(field) or "").strip() != str(expected_payload.get(field) or "").strip():
            return True
    return False


def _reconcile_supabase_documents(*, source: str = "supabase_import") -> dict[str, int]:
    request_id = new_ingestion_request_id()
    if POLICYGPT_OFFLINE_MODE or not SUPABASE_SYNC_ENABLED:
        return {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0}

    try:
        with named_database_lock(scope="supabase-import", resource="global", timeout_seconds=0.0):
            try:
                items = refresh_pdf_list_cache()
            except SupabaseStorageError as exc:
                diagnostics = supabase_runtime_status(force_refresh=False)
                logger.warning(
                    "SUPABASE_STARTUP_SYNC_LIST_FAILED | bucket=%s status=%s ready=%s "
                    "url_configured=%s service_role_configured=%s detail=%s",
                    diagnostics.get("bucket"),
                    diagnostics.get("status"),
                    diagnostics.get("ready"),
                    diagnostics.get("url_configured"),
                    diagnostics.get("service_role_configured"),
                    str(exc)[:300],
                )
                return {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0}

            if not items:
                return {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0}

            supabase_paths = sorted(
                {
                    _storage_item_path(item)
                    for item in items
                    if _storage_item_path(item).lower().endswith(".pdf")
                }
            )
            if not supabase_paths:
                return {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0}

            with SessionLocal() as session:
                existing_documents = (
                    session.query(Document)
                    .filter(Document.document_type == "policy")
                    .order_by(Document.id.asc())
                    .all()
                )
            indexes = _document_indexes(existing_documents)

            imported_count = 0
            updated_count = 0
            queued_count = 0

            for storage_path in supabase_paths:
                file_request_id = new_ingestion_request_id()
                filename = storage_path
                original_filename = _policy_original_filename(storage_path)
                public_url = _fallback_public_url(storage_path)

                try:
                    file_bytes = download_pdf_bytes(storage_path)
                except Exception:
                    logger.warning("Supabase startup sync could not download %s", storage_path, exc_info=True)
                    continue

                document_hash = compute_checksum(file_bytes)
                with _RECONCILED_HASHES_LOCK:
                    if document_hash in _RECONCILED_HASHES:
                        log_event(
                            "DOCUMENT_RECONCILE_SKIPPED",
                            document_hash=document_hash,
                            storage_path=storage_path,
                            reason="hash_already_reconciled",
                        )
                        continue
                storage_fingerprint = compute_storage_fingerprint(
                    file_bytes=file_bytes,
                    document_hash=document_hash,
                    stored_filename=Path(storage_path).name,
                    storage_path=storage_path,
                )
                existing_document = _match_existing_document(
                    indexes,
                    filename=filename,
                    storage_path=storage_path,
                    original_filename=original_filename,
                    document_hash=document_hash,
                    storage_fingerprint=storage_fingerprint,
                )
                matched_exact_supabase_path = bool(
                    existing_document is not None
                    and (
                        indexes["by_filename"].get(filename) is existing_document
                        or indexes["by_storage_path"].get(storage_path) is existing_document
                    )
                )
                existing_storage_backend = str(getattr(existing_document, "storage_backend", None) or "").strip().lower()
                existing_storage_path = _normalized_storage_path_for_document(existing_document) if existing_document else ""
                existing_hash = str(getattr(existing_document, "document_hash", None) or "").strip()
                duplicate_supabase_object = bool(
                    existing_document is not None
                    and existing_storage_backend == "supabase"
                    and existing_hash == document_hash
                    and existing_storage_path
                    and existing_storage_path != storage_path
                    and not matched_exact_supabase_path
                )
                if duplicate_supabase_object:
                    with _RECONCILED_HASHES_LOCK:
                        _RECONCILED_HASHES.add(document_hash)
                    log_event(
                        "EMBEDDING_SKIPPED_DUPLICATE",
                        document_id=str(existing_document.id),
                        document_hash=document_hash,
                        storage_path=storage_path,
                        canonical_storage_path=existing_storage_path,
                        reason="duplicate_supabase_object_hash_match",
                    )
                    log_event(
                        "VECTOR_REUSED",
                        document_id=str(existing_document.id),
                        document_hash=document_hash,
                        storage_path=storage_path,
                        canonical_storage_path=existing_storage_path,
                        reason="duplicate_supabase_object_hash_match",
                    )
                    log_event(
                        "DOCUMENT_RECONCILED",
                        document_id=str(existing_document.id),
                        document_hash=document_hash,
                        storage_backend="supabase",
                        storage_path=storage_path,
                        canonical_storage_path=existing_storage_path,
                        action="duplicate_supabase_object_vector_reused",
                        queued=False,
                    )
                    log_ingestion_trace(
                        request_id=file_request_id,
                        document_id=str(existing_document.id),
                        filename=filename,
                        document_hash=document_hash,
                        operation_type="supabase_document_reconciled",
                        source=source,
                        insert_attempted=True,
                        insert_skipped=True,
                        skip_reason="duplicate_supabase_object_hash_match",
                    )
                    continue
                existing_status = normalize_document_status(getattr(existing_document, "embedding_status", None))
                content_changed = existing_document is None or str(getattr(existing_document, "document_hash", None) or "").strip() != document_hash
                metadata_changed = existing_document is None or any(
                    (
                        str(getattr(existing_document, "filename", None) or "").strip() != filename,
                        str(getattr(existing_document, "original_filename", None) or "").strip() != original_filename,
                        str(getattr(existing_document, "url", None) or "").strip() != public_url,
                        str(getattr(existing_document, "storage_backend", None) or "").strip().lower() != "supabase",
                        _normalized_storage_path_for_document(existing_document) != storage_path,
                        str(getattr(existing_document, "document_type", None) or "").strip().lower() != "policy",
                        str(getattr(existing_document, "scope", None) or "").strip().lower() != "company",
                        str(getattr(existing_document, "bucket_type", None) or "").strip().lower() != "company",
                        str(getattr(existing_document, "mime_type", None) or "").strip() != "application/pdf",
                        int(getattr(existing_document, "file_size", 0) or 0) != len(file_bytes),
                        str(getattr(existing_document, "document_hash", None) or "").strip() != document_hash,
                        str(getattr(existing_document, "storage_fingerprint", None) or "").strip() != storage_fingerprint,
                        str(getattr(existing_document, "tenant_id", None) or "default").strip() != "default",
                        str(getattr(existing_document, "vector_collection", None) or "").strip() != VECTOR_COLLECTION_NAME,
                        str(getattr(existing_document, "metadata_version", None) or "").strip() != "v9",
                    )
                )
                desired_status = DOCUMENT_STATUS_INDEXING if content_changed else existing_status

                try:
                    if existing_document is None:
                        document_record = upsert_document(
                            filename=filename,
                            original_filename=original_filename,
                            url=public_url,
                            storage_backend="supabase",
                            storage_path=storage_path,
                            local_source_path=None,
                            embedding_status=desired_status,
                            uploaded_by=None,
                            owner_user_id=None,
                            document_type="policy",
                            scope="company",
                            bucket_type="company",
                            upload_status="uploaded",
                            file_size=len(file_bytes),
                            mime_type="application/pdf",
                            embedding_version=current_embedding_version(),
                            vector_collection=VECTOR_COLLECTION_NAME,
                            document_hash=document_hash,
                            storage_fingerprint=storage_fingerprint,
                            metadata_version="v9",
                            tenant_id="default",
                            request_id=file_request_id,
                            source=source,
                        )
                        imported_count += 1
                    elif metadata_changed:
                        document_record = update_document_record(
                            int(existing_document.id),
                            filename=filename,
                            original_filename=original_filename,
                            url=public_url,
                            storage_backend="supabase",
                            storage_path=storage_path,
                            local_source_path=None,
                            embedding_status=desired_status,
                            uploaded_by=getattr(existing_document, "uploaded_by", None),
                            owner_user_id=getattr(existing_document, "owner_user_id", None),
                            document_type="policy",
                            scope="company",
                            bucket_type="company",
                            upload_status="uploaded",
                            file_size=len(file_bytes),
                            mime_type="application/pdf",
                            embedding_version=str(
                                getattr(existing_document, "embedding_version", None)
                                or current_embedding_version()
                            ).strip(),
                            vector_collection=VECTOR_COLLECTION_NAME,
                            document_hash=document_hash,
                            storage_fingerprint=storage_fingerprint,
                            metadata_version="v9",
                            tenant_id="default",
                        )
                        updated_count += 1
                    else:
                        document_record = existing_document

                    _update_document_indexes(indexes, document_record)

                    should_queue = bool(document_record) and (
                        content_changed or existing_status != DOCUMENT_STATUS_ACTIVE
                    )
                    if should_queue and document_record is not None and not is_document_job_running(document_record.id):
                        start_document_reindex_job(
                            int(document_record.id),
                            user_id=0,
                            request_id=file_request_id,
                            source=source,
                        )
                        queued_count += 1
                    elif document_record is not None and existing_status == DOCUMENT_STATUS_ACTIVE and not content_changed:
                        log_event(
                            "VECTOR_REUSED",
                            document_id=str(document_record.id),
                            document_hash=document_hash,
                            storage_path=storage_path,
                            reason="mysql_active_and_vectors_present",
                        )

                    if document_record is not None:
                        with _RECONCILED_HASHES_LOCK:
                            _RECONCILED_HASHES.add(document_hash)
                        action = "registered" if existing_document is None else (
                            "updated" if metadata_changed else "verified"
                        )
                        log_event(
                            "DOCUMENT_RECONCILED",
                            document_id=str(document_record.id),
                            document_hash=document_hash,
                            storage_backend="supabase",
                            storage_path=storage_path,
                            action=action,
                            queued=bool(should_queue),
                        )
                        log_ingestion_trace(
                            request_id=file_request_id,
                            document_id=str(document_record.id),
                            filename=filename,
                            document_hash=document_hash,
                            operation_type="supabase_document_registered" if existing_document is None else "supabase_document_reconciled",
                            source=source,
                            insert_attempted=True,
                            insert_skipped=existing_document is not None and not metadata_changed,
                        )
                except Exception:
                    logger.warning("Supabase startup sync failed for %s", storage_path, exc_info=True)

            if imported_count or updated_count:
                refresh_document_runtime_cache()

            log_event(
                "supabase_import_complete",
                supabase_count=len(supabase_paths),
                imported_count=imported_count,
                updated_count=updated_count,
                queued_count=queued_count,
            )
            return {
                "supabase_files": len(supabase_paths),
                "imported_count": imported_count,
                "updated_count": updated_count,
                "queued_count": queued_count,
            }
    except TimeoutError:
        log_ingestion_trace(
            request_id=request_id,
            operation_type="supabase_import_lock_skipped",
            source=source,
            insert_skipped=True,
        )
        return {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0}


def import_unregistered_supabase_documents(*, source: str = "supabase_import") -> int:
    return int(_reconcile_supabase_documents(source=source).get("imported_count", 0) or 0)


def _resolved_local_policy_source() -> Path:
    source_dir = Path(LOCAL_MIGRATION_SOURCE)
    if not source_dir.is_absolute():
        source_dir = Path.cwd() / source_dir
    return source_dir.resolve()


def _relative_local_storage_path(pdf_path: Path, source_dir: Path) -> str:
    resolved_pdf = pdf_path.resolve()
    workspace_root = Path.cwd().resolve()

    for candidate_root in (workspace_root, source_dir.parent.resolve(), source_dir.resolve()):
        try:
            return str(resolved_pdf.relative_to(candidate_root)).replace("\\", "/")
        except Exception:
            continue

    return pdf_path.name


def synchronize_local_policy_documents(*, source: str = "local_policy_sync") -> dict[str, int]:
    request_id = new_ingestion_request_id()
    source_dir = _resolved_local_policy_source()
    if not source_dir.exists() or not source_dir.is_dir():
        return {"imported_count": 0, "updated_count": 0, "queued_count": 0}

    pdf_paths = sorted(
        path.resolve()
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdf_paths:
        return {"imported_count": 0, "updated_count": 0, "queued_count": 0}

    try:
        with named_database_lock(scope="local-policy-sync", resource=str(source_dir), timeout_seconds=0.0):
            with SessionLocal() as session:
                existing_documents = (
                    session.query(Document)
                    .filter(Document.document_type == "policy")
                    .all()
                )
            indexes = _document_indexes(existing_documents)

            imported_count = 0
            updated_count = 0
            queued_count = 0

            for pdf_path in pdf_paths:
                try:
                    file_bytes = pdf_path.read_bytes()
                    if not file_bytes:
                        logger.warning("LOCAL_POLICY_SYNC_SKIP | file=%s reason=empty_file", pdf_path)
                        continue

                    storage_name = pdf_path.name
                    storage_path = _relative_local_storage_path(pdf_path, source_dir)
                    local_source_path = str(pdf_path)
                    document_hash = compute_checksum(file_bytes)
                    storage_fingerprint = compute_storage_fingerprint(
                        file_bytes=file_bytes,
                        document_hash=document_hash,
                        stored_filename=storage_name,
                        local_source_path=local_source_path,
                        storage_path=storage_path,
                    )
                    existing_document = _match_existing_document(
                        indexes,
                        filename=storage_name,
                        storage_path=storage_path,
                        original_filename=storage_name,
                        document_hash=document_hash,
                        storage_fingerprint=storage_fingerprint,
                    )
                    registered_filename = storage_name
                    existing_hash = str(getattr(existing_document, "document_hash", None) or "").strip()
                    existing_storage_path = str(getattr(existing_document, "storage_path", None) or "").strip()
                    existing_local_path = str(getattr(existing_document, "local_source_path", None) or "").strip()
                    existing_file_size = int(getattr(existing_document, "file_size", 0) or 0)
                    existing_status = normalize_document_status(getattr(existing_document, "embedding_status", None))
                    content_changed = existing_document is None or existing_hash != document_hash

                    metadata_changed = existing_document is None or any(
                        (
                            existing_storage_path != storage_path,
                            existing_local_path != local_source_path,
                            existing_file_size != int(pdf_path.stat().st_size or 0),
                            str(getattr(existing_document, "storage_backend", None) or "").strip().lower() != "local",
                            str(getattr(existing_document, "filename", None) or "").strip() != registered_filename,
                            str(getattr(existing_document, "original_filename", None) or "").strip() != storage_name,
                            str(getattr(existing_document, "mime_type", None) or "").strip() != "application/pdf",
                            str(getattr(existing_document, "vector_collection", None) or "").strip() != VECTOR_COLLECTION_NAME,
                            str(getattr(existing_document, "metadata_version", None) or "").strip() != "v9",
                            str(getattr(existing_document, "tenant_id", None) or "default").strip() != "default",
                            str(getattr(existing_document, "document_hash", None) or "").strip() != document_hash,
                            str(getattr(existing_document, "storage_fingerprint", None) or "").strip() != storage_fingerprint,
                        )
                    )
                    desired_status = DOCUMENT_STATUS_INDEXING if content_changed else existing_status

                    if metadata_changed:
                        file_request_id = new_ingestion_request_id()
                        if existing_document is None:
                            document_record = upsert_document(
                                filename=registered_filename,
                                original_filename=storage_name,
                                url="",
                                storage_backend="local",
                                storage_path=storage_path,
                                local_source_path=local_source_path,
                                embedding_status=desired_status,
                                uploaded_by=None,
                                owner_user_id=None,
                                document_type="policy",
                                scope="company",
                                bucket_type="company",
                                upload_status="uploaded",
                                file_size=int(pdf_path.stat().st_size or 0),
                                mime_type="application/pdf",
                                embedding_version=current_embedding_version(),
                                vector_collection=VECTOR_COLLECTION_NAME,
                                document_hash=document_hash,
                                storage_fingerprint=storage_fingerprint,
                                metadata_version="v9",
                                tenant_id="default",
                                request_id=file_request_id,
                                source=source,
                            )
                        else:
                            document_record = update_document_record(
                                int(existing_document.id),
                                filename=registered_filename,
                                original_filename=storage_name,
                                url="",
                                storage_backend="local",
                                storage_path=storage_path,
                                local_source_path=local_source_path,
                                embedding_status=desired_status,
                                uploaded_by=getattr(existing_document, "uploaded_by", None),
                                owner_user_id=getattr(existing_document, "owner_user_id", None),
                                document_type="policy",
                                scope="company",
                                bucket_type="company",
                                upload_status="uploaded",
                                file_size=int(pdf_path.stat().st_size or 0),
                                mime_type="application/pdf",
                                embedding_version=str(
                                    getattr(existing_document, "embedding_version", None)
                                    or current_embedding_version()
                                ).strip(),
                                vector_collection=VECTOR_COLLECTION_NAME,
                                document_hash=document_hash,
                                storage_fingerprint=storage_fingerprint,
                                metadata_version="v9",
                                tenant_id="default",
                            )
                        if existing_document is None:
                            imported_count += 1
                            operation_type = "local_policy_document_registered"
                        else:
                            updated_count += 1
                            operation_type = "local_policy_document_updated"

                        _update_document_indexes(indexes, document_record)

                        log_event(
                            "local_policy_document_synced",
                            action="imported" if existing_document is None else "updated",
                            filename=registered_filename,
                            original_filename=storage_name,
                            document_id=str(document_record.id),
                            storage_path=storage_path,
                        )
                        log_ingestion_trace(
                            request_id=file_request_id,
                            document_id=str(document_record.id),
                            filename=registered_filename,
                            document_hash=document_hash,
                            operation_type=operation_type,
                            source=source,
                            insert_attempted=True,
                            insert_skipped=False,
                        )
                    else:
                        document_record = existing_document
                        file_request_id = request_id

                    should_queue = bool(document_record) and (
                        content_changed
                        or existing_status != DOCUMENT_STATUS_ACTIVE
                    )
                    if should_queue and document_record is not None and not is_document_job_running(document_record.id):
                        start_document_reindex_job(
                            int(document_record.id),
                            user_id=0,
                            request_id=file_request_id,
                            source=source,
                        )
                        queued_count += 1
                except Exception:
                    logger.warning("synchronize_local_policy_documents: failed for %s", pdf_path, exc_info=True)

            if imported_count or updated_count:
                refresh_document_runtime_cache()

            log_event(
                "local_policy_sync_complete",
                source_dir=str(source_dir),
                imported_count=imported_count,
                updated_count=updated_count,
                queued_count=queued_count,
            )
            return {
                "imported_count": imported_count,
                "updated_count": updated_count,
                "queued_count": queued_count,
            }
    except TimeoutError:
        log_ingestion_trace(
            request_id=request_id,
            operation_type="local_policy_sync_lock_skipped",
            source=source,
            insert_skipped=True,
        )
        return {"imported_count": 0, "updated_count": 0, "queued_count": 0}


def _supabase_pdf_names():
    if not has_cached_pdf_list():
        raise SupabaseStorageError("Supabase list cache is not initialized.")

    items = get_cached_pdf_list()
    resolved_names = set()
    for item in items or []:
        storage_path = _storage_item_path(item)
        if storage_path.lower().endswith(".pdf"):
            resolved_names.add(storage_path)

    return resolved_names


def _vector_document_entry_counts():
    from backend.rag.vector_store import get_vector_db

    try:
        vector_db = get_vector_db()
        try:
            all_payloads = []
            next_offset = None
            while True:
                scroll_kwargs = dict(
                    collection_name=VECTOR_COLLECTION_NAME,
                    limit=1000,
                    with_payload=True,
                    with_vectors=False,
                )
                if next_offset is not None:
                    scroll_kwargs["offset"] = next_offset
                points, next_offset = vector_db.scroll(**scroll_kwargs)
                all_payloads.extend([point.payload for point in points])
                if next_offset is None:
                    break
            records = {"metadatas": all_payloads}
        except Exception as exc:
            logger.warning("Qdrant paginated scroll failed: %s", exc)
            records = {"metadatas": []}
    except Exception:
        logger.warning("Could not scan vector metadata during maintenance.", exc_info=True)
        return {}, False

    counts = {}
    for metadata in records.get("metadatas", []) or []:
        document_id = str((metadata or {}).get("document_id") or "").strip()
        if document_id:
            counts[document_id] = counts.get(document_id, 0) + 1

    log_event(
        "VECTOR_ENTRY_SCAN",
        total_points=sum(counts.values()),
        distinct_document_ids=len(counts),
        document_ids=sorted(counts.keys()),
    )
    return counts, True


def _sorted_document_ids(document_ids):
    def sort_key(value):
        normalized = str(value or "").strip()
        return (0, int(normalized)) if normalized.isdigit() else (1, normalized)

    return sorted({str(value).strip() for value in document_ids or [] if str(value).strip()}, key=sort_key)


def _build_runtime_context(document):
    return {
        "filename": document.filename or "",
        "original_filename": document.original_filename or "",
        "document_scope": document.document_type or "policy",
        "user_id": document.uploaded_by if document.document_type != "policy" else "",
    }


def _storage_document_present(document, supabase_names):
    storage_backend = str(document.storage_backend or "").strip().lower()
    if storage_backend == "supabase":
        if supabase_names is None:
            return True
        storage_candidates = {
            str(document.filename or "").strip(),
            str(getattr(document, "storage_path", None) or "").strip(),
        }
        normalized_candidates = {
            candidate.replace("\\", "/")
            for candidate in storage_candidates
            if candidate
        }
        return bool(normalized_candidates & set(supabase_names))

    import re as _re
    from pathlib import Path as _Path

    if document.filename and _re.match(r"^\d{13}_", _Path(document.filename).name):
        if supabase_names is None:
            return True
        return bool(document.filename in supabase_names)

    local_source_path = str(document.local_source_path or "").strip()
    if local_source_path:
        return Path(local_source_path).exists()

    storage_path = str(getattr(document, "storage_path", None) or "").strip()
    if storage_path:
        return Path(storage_path).exists()

    return False


def _invalidate_runtime_state():
    get_policy_chunks.cache_clear()
    invalidate_document_runtime_cache()
    invalidate_vector_integrity_cache()
    bump_vector_cache_version()
    refresh_document_runtime_cache()


def _queue_reindex_candidates(document_ids, *, limit: int | None = None, source: str = "document_sync"):
    queued_ids = []
    normalized_ids = sorted(
        {int(str(item).strip()) for item in document_ids or [] if str(item).strip().isdigit()}
    )
    for document_id in normalized_ids:
        if limit is not None and len(queued_ids) >= limit:
            break
        if is_document_job_running(document_id):
            continue
        try:
            start_document_reindex_job(
                document_id,
                user_id=0,
                request_id=new_ingestion_request_id(),
                source=source,
            )
            queued_ids.append(document_id)
        except Exception:
            logger.warning("Could not queue background reindex for document %s", document_id, exc_info=True)

    if queued_ids:
        log_event("document_reindex_queued", document_ids=queued_ids, count=len(queued_ids))
    return queued_ids


def synchronize_document_services():
    request_id = new_ingestion_request_id()
    report = _empty_sync_report()
    report.update(
        {
            "status": "running",
            "mode": "full",
            "generation_id": _next_sync_generation_id(),
            "supabase_status": supabase_runtime_status(force_refresh=False),
        }
    )
    log_event(
        "STARTUP_RECONCILIATION",
        request_id=request_id,
        phase="start",
        order=[
            "supabase",
            "mysql",
            "qdrant_validation",
            "metadata_repair",
            "orphan_vector_cleanup",
            "queue_missing_embeddings",
        ],
    )
    try:
        with named_database_lock(scope="document-sync", resource="global", timeout_seconds=0.0):
            if query_traffic_active():
                log_event(
                    "DOCUMENT_SYNC_PAUSED",
                    reason=query_pause_reason() or "query_active",
                    active_queries=query_active_count(),
                )
                report.update({"status": "paused", "completed": False})
                return set_last_document_sync_report(report)

            source_dir = _resolved_local_policy_source()
            if source_dir.exists() and source_dir.is_dir():
                report["local_seed_files"] = len(
                    [
                        path
                        for path in source_dir.rglob("*")
                        if path.is_file() and path.suffix.lower() == ".pdf"
                    ]
                )

            local_sync_allowed = bool(POLICYGPT_OFFLINE_MODE or not SUPABASE_SYNC_ENABLED)
            if local_sync_allowed:
                try:
                    local_sync = synchronize_local_policy_documents(source="system_sync")
                    report["missing_registry_rows"] = int(report["missing_registry_rows"]) + int(local_sync["imported_count"])
                    report["metadata_repairs"] = int(report["metadata_repairs"]) + int(local_sync["updated_count"])
                    report["queued_reindex"] = int(report["queued_reindex"]) + int(local_sync["queued_count"])
                except Exception:
                    logger.warning("synchronize_document_services: local policy sync failed", exc_info=True)
            else:
                log_event(
                    "LOCAL_POLICY_SYNC_SKIPPED",
                    reason="supabase_authoritative",
                    offline_mode=bool(POLICYGPT_OFFLINE_MODE),
                    supabase_sync_enabled=bool(SUPABASE_SYNC_ENABLED),
                    local_seed_files=report["local_seed_files"],
                )

            if SUPABASE_SYNC_ENABLED and not POLICYGPT_OFFLINE_MODE:
                try:
                    supabase_sync = _reconcile_supabase_documents(source="system_sync")
                    report["supabase_files"] = int(supabase_sync.get("supabase_files", 0) or 0)
                    report["missing_registry_rows"] = int(report["missing_registry_rows"]) + int(
                        supabase_sync.get("imported_count", 0) or 0
                    )
                    report["metadata_repairs"] = int(report["metadata_repairs"]) + int(
                        supabase_sync.get("updated_count", 0) or 0
                    )
                    report["queued_reindex"] = int(report["queued_reindex"]) + int(
                        supabase_sync.get("queued_count", 0) or 0
                    )
                except Exception:
                    logger.warning("synchronize_document_services: Supabase import step failed", exc_info=True)

            supabase_names = None
            if SUPABASE_SYNC_ENABLED and not POLICYGPT_OFFLINE_MODE:
                try:
                    supabase_names = _supabase_pdf_names()
                except SupabaseStorageError:
                    logger.warning("Document synchronization skipped Supabase comparison; using cached metadata only.")

            from backend.rag.qdrant_resilience import get_qdrant_resilience

            qdrant_resilience = get_qdrant_resilience()
            vector_scan = _scan_vector_documents()
            vector_states = dict(vector_scan.get("documents") or {})
            vector_scan_ready = bool(vector_scan.get("scan_ready"))
            report["qdrant_documents"] = len(vector_states)
            vector_state_changed = False

            malformed_point_ids = [point_id for point_id in vector_scan.get("malformed_point_ids", []) if point_id]
            if malformed_point_ids:
                try:
                    removed_count = qdrant_resilience.delete_point_ids(malformed_point_ids)
                    report["orphan_vectors_removed"] = int(report["orphan_vectors_removed"]) + int(removed_count)
                    vector_state_changed = vector_state_changed or bool(removed_count)
                except Exception:
                    logger.warning("Could not remove malformed Qdrant points during startup sync.", exc_info=True)

            runtime_contexts = {}
            removed_documents = []
            mysql_active_document_ids = set()
            metadata_changed = False
            reindex_candidate_ids = set()

            with SessionLocal() as session:
                documents = session.query(Document).order_by(Document.id.asc()).all()
                for document in documents:
                    document_id = str(document.id)
                    normalized_status = normalize_document_status(document.embedding_status)
                    if document.embedding_status != normalized_status:
                        document.embedding_status = normalized_status
                        metadata_changed = True

                    if not document.original_filename:
                        document.original_filename = _policy_original_filename(document.filename or "") or document.filename or ""
                        metadata_changed = True
                    if not document.vector_collection:
                        document.vector_collection = VECTOR_COLLECTION_NAME
                        metadata_changed = True
                    if not getattr(document, "storage_path", None):
                        document.storage_path = document.filename or document.local_source_path or ""
                        metadata_changed = True
                    if not getattr(document, "scope", None):
                        document.scope = "company" if str(document.document_type or "").strip().lower() == "policy" else "personal"
                        metadata_changed = True
                    if not getattr(document, "bucket_type", None):
                        document.bucket_type = document.scope
                        metadata_changed = True
                    if not getattr(document, "mime_type", None):
                        document.mime_type = "application/pdf"
                        metadata_changed = True
                    if not getattr(document, "upload_status", None):
                        document.upload_status = "uploaded"
                        metadata_changed = True
                    if not getattr(document, "embedding_version", None):
                        document.embedding_version = current_embedding_version()
                        metadata_changed = True
                    if not getattr(document, "metadata_version", None):
                        document.metadata_version = "v9"
                        metadata_changed = True

                    normalized_chunk_count = max(0, int(document.chunk_count or 0))
                    if document.chunk_count is None or int(document.chunk_count or 0) != normalized_chunk_count:
                        document.chunk_count = normalized_chunk_count
                        metadata_changed = True

                    if not _storage_document_present(document, supabase_names):
                        removed_documents.append(
                            {
                                "document_id": document_id,
                                "filename": document.filename or "",
                                "local_source_path": document.local_source_path or "",
                                "storage_backend": document.storage_backend or "",
                                "reason": "storage_missing",
                            }
                        )
                        document.upload_status = "storage_missing"
                        document.embedding_status = DOCUMENT_STATUS_FAILED
                        document.chunk_count = 0
                        metadata_changed = True
                        continue

                    if normalized_status in {DOCUMENT_STATUS_DELETING, DOCUMENT_STATUS_DELETED}:
                        removed_documents.append(
                            {
                                "document_id": document_id,
                                "filename": document.filename or "",
                                "local_source_path": document.local_source_path or "",
                                "storage_backend": document.storage_backend or "",
                                "reason": "terminal_delete_cleanup",
                            }
                        )
                        session.delete(document)
                        metadata_changed = True
                        continue

                    mysql_active_document_ids.add(document_id)
                    if not vector_scan_ready:
                        runtime_contexts[document_id] = _build_runtime_context(document)
                        continue

                    vector_state = vector_states.get(document_id)
                    active_job_running = is_document_job_running(document_id)
                    stale_document_fixed = False

                    if vector_state is None:
                        if document.chunk_count != 0:
                            document.chunk_count = 0
                            metadata_changed = True
                        if not active_job_running:
                            if document.embedding_status != DOCUMENT_STATUS_INDEXING:
                                document.embedding_status = DOCUMENT_STATUS_INDEXING
                                metadata_changed = True
                            reindex_candidate_ids.add(document_id)
                            stale_document_fixed = True
                    else:
                        duplicate_point_ids = sorted(set(vector_state.get("duplicate_point_ids") or set()))
                        if duplicate_point_ids:
                            try:
                                removed_count = qdrant_resilience.delete_point_ids(
                                    duplicate_point_ids,
                                    document_id=document_id,
                                )
                                report["duplicate_vectors_removed"] = int(report["duplicate_vectors_removed"]) + int(
                                    removed_count
                                )
                                vector_state_changed = vector_state_changed or bool(removed_count)
                                stale_document_fixed = True
                            except Exception:
                                logger.warning(
                                    "Could not remove duplicate vector points for document %s",
                                    document_id,
                                    exc_info=True,
                                )
                        legacy_alias_point_ids = sorted(set(vector_state.get("legacy_alias_point_ids") or set()))
                        legacy_alias_keys = sorted(set(vector_state.get("legacy_alias_keys") or set()))
                        if legacy_alias_point_ids and legacy_alias_keys:
                            try:
                                removed_alias_count = qdrant_resilience.delete_payload_keys(
                                    legacy_alias_point_ids,
                                    legacy_alias_keys,
                                    document_id=document_id,
                                )
                                report["metadata_repairs"] = int(report["metadata_repairs"]) + int(removed_alias_count)
                                vector_state_changed = vector_state_changed or bool(removed_alias_count)
                                stale_document_fixed = True
                                log_event(
                                    "PAYLOAD_REPAIR",
                                    document_id=document_id,
                                    action="legacy_aliases_removed",
                                    point_count=removed_alias_count,
                                    keys=legacy_alias_keys,
                                )
                            except Exception:
                                logger.warning(
                                    "Could not remove legacy payload aliases for document %s",
                                    document_id,
                                    exc_info=True,
                                )

                        unique_count = int(vector_state.get("count", 0) or 0)
                        if vector_state.get("missing_text") or vector_state.get("invalid_payload"):
                            log_event(
                                "PAYLOAD_REPAIR",
                                document_id=document_id,
                                action="queue_reindex_for_invalid_payload",
                                missing_text=bool(vector_state.get("missing_text")),
                                invalid_payload=bool(vector_state.get("invalid_payload")),
                                invalid_point_count=len(vector_state.get("invalid_point_ids") or []),
                            )
                            if document.chunk_count != 0:
                                document.chunk_count = 0
                                metadata_changed = True
                            if document.embedding_status != DOCUMENT_STATUS_INDEXING:
                                document.embedding_status = DOCUMENT_STATUS_INDEXING
                                metadata_changed = True
                            if not active_job_running:
                                reindex_candidate_ids.add(document_id)
                            stale_document_fixed = True
                        else:
                            expected_payload = _canonical_document_payload(document)
                            unique_point_ids = [
                                point_id for point_id in vector_state.get("unique_point_ids", []) if point_id
                            ]
                            payload_mismatch = any(
                                _vector_payload_mismatch(payload, expected_payload)
                                for payload in vector_state.get("payloads", [])
                            )
                            if payload_mismatch and unique_point_ids:
                                try:
                                    qdrant_resilience.set_payload(
                                        unique_point_ids,
                                        expected_payload,
                                        document_id=document_id,
                                    )
                                    report["metadata_repairs"] = int(report["metadata_repairs"]) + len(unique_point_ids)
                                    vector_state_changed = True
                                    stale_document_fixed = True
                                    log_event(
                                        "PAYLOAD_REPAIR",
                                        document_id=document_id,
                                        action="canonical_metadata_set",
                                        point_count=len(unique_point_ids),
                                        fields=sorted(expected_payload.keys()),
                                    )
                                except Exception:
                                    logger.warning(
                                        "Could not repair vector payload metadata for document %s",
                                        document_id,
                                        exc_info=True,
                                    )
                                    if document.chunk_count != 0:
                                        document.chunk_count = 0
                                        metadata_changed = True
                                    if document.embedding_status != DOCUMENT_STATUS_INDEXING:
                                        document.embedding_status = DOCUMENT_STATUS_INDEXING
                                        metadata_changed = True
                                    if not active_job_running:
                                        reindex_candidate_ids.add(document_id)
                                    stale_document_fixed = True

                            if unique_count > 0:
                                if document.chunk_count != unique_count:
                                    document.chunk_count = unique_count
                                    metadata_changed = True
                                if not active_job_running and document.embedding_status != DOCUMENT_STATUS_ACTIVE:
                                    document.embedding_status = DOCUMENT_STATUS_ACTIVE
                                    metadata_changed = True
                            else:
                                if document.chunk_count != 0:
                                    document.chunk_count = 0
                                    metadata_changed = True
                                if not active_job_running:
                                    if document.embedding_status != DOCUMENT_STATUS_INDEXING:
                                        document.embedding_status = DOCUMENT_STATUS_INDEXING
                                        metadata_changed = True
                                    reindex_candidate_ids.add(document_id)
                                    stale_document_fixed = True

                    if stale_document_fixed:
                        report["stale_documents_fixed"] = int(report["stale_documents_fixed"]) + 1

                    runtime_contexts[document_id] = _build_runtime_context(document)

                if metadata_changed:
                    session.commit()

            removed_document_ids = {
                str(item.get("document_id") or "").strip()
                for item in removed_documents
                if str(item.get("document_id") or "").strip()
            }
            orphan_document_ids = _sorted_document_ids(
                set(vector_states) - mysql_active_document_ids - removed_document_ids
            )
            for orphan_document_id in orphan_document_ids:
                try:
                    qdrant_resilience.delete_by_document_id(orphan_document_id)
                    report["orphan_vectors_removed"] = int(report["orphan_vectors_removed"]) + int(
                        len((vector_states.get(orphan_document_id) or {}).get("point_ids", []) or [])
                    )
                    vector_state_changed = True
                except Exception:
                    logger.warning(
                        "Could not remove orphan vectors for document %s during startup sync",
                        orphan_document_id,
                        exc_info=True,
                    )

            context_changed = sync_document_contexts(runtime_contexts)
            for removed_document in removed_documents:
                document_id = removed_document["document_id"]
                filename = str(removed_document.get("filename") or "")
                local_source_path = str(removed_document.get("local_source_path") or "")
                storage_backend = str(removed_document.get("storage_backend") or "").strip().lower()
                reason = removed_document.get("reason") or "document_sync_cleanup"

                if local_source_path:
                    cleanup_file(local_source_path)
                if filename and reason == "terminal_delete_cleanup":
                    try:
                        delete_document_asset(
                            storage_backend=storage_backend or "local",
                            file_name=filename,
                            local_source_path=local_source_path,
                        )
                    except Exception:
                        logger.warning("Could not remove storage file for document %s", document_id, exc_info=True)

                try:
                    delete_document_vectors(document_id)
                    report["orphan_vectors_removed"] = int(report["orphan_vectors_removed"]) + int(
                        len((vector_states.get(document_id) or {}).get("point_ids", []) or [])
                    )
                    vector_state_changed = True
                except Exception:
                    logger.warning("Could not remove vectors for document %s during sync", document_id, exc_info=True)

                try:
                    unregister_document_context(document_id)
                except Exception:
                    logger.warning("Could not remove runtime context for document %s", document_id, exc_info=True)

                log_event("document_storage_mismatch", document_id=document_id, filename=filename, action=reason)

            if metadata_changed or removed_documents or context_changed or vector_state_changed:
                _invalidate_runtime_state()

            recovery_ids = _sorted_document_ids(reindex_candidate_ids)
            queued_reindex_ids = _queue_reindex_candidates(recovery_ids, source="document_sync")
            report["queued_reindex"] = int(report["queued_reindex"]) + len(queued_reindex_ids)
            try:
                from backend.core.indexing_queue import repair_stale_failed_jobs

                queue_repair = repair_stale_failed_jobs()
                report["stale_queue_jobs_repaired"] = int(queue_repair.get("repaired_count", 0) or 0)
            except Exception:
                logger.warning("Could not repair stale indexing queue jobs during sync", exc_info=True)
            report["mysql_documents"] = len(mysql_active_document_ids)
            report["supabase_status"] = supabase_runtime_status(force_refresh=False)
            report["degraded"] = bool((report["supabase_status"] or {}).get("status") == "unavailable")
            report["status"] = "complete"
            report["completed"] = True
            final_report = set_last_document_sync_report(report)

            logger.info(
                "SYNC REPORT: supabase_files=%s mysql_documents=%s qdrant_documents=%s "
                "missing_registry_rows=%s queued_reindex=%s orphan_vectors_removed=%s "
                "duplicate_vectors_removed=%s stale_documents_fixed=%s",
                final_report["supabase_files"],
                final_report["mysql_documents"],
                final_report["qdrant_documents"],
                final_report["missing_registry_rows"],
                final_report["queued_reindex"],
                final_report["orphan_vectors_removed"],
                final_report["duplicate_vectors_removed"],
                final_report["stale_documents_fixed"],
            )
            log_event(
                "SYNC_REPORT",
                **final_report,
            )
            log_event(
                "document_sync_complete",
                active_count=len(mysql_active_document_ids),
                removed_count=len(removed_documents),
                qdrant_documents=final_report["qdrant_documents"],
                reindex_candidates=len(recovery_ids),
                queued_reindex_count=len(queued_reindex_ids),
                orphan_vectors_removed=final_report["orphan_vectors_removed"],
                duplicate_vectors_removed=final_report["duplicate_vectors_removed"],
                stale_documents_fixed=final_report["stale_documents_fixed"],
                stale_queue_jobs_repaired=final_report["stale_queue_jobs_repaired"],
                metadata_changed=metadata_changed,
                context_changed=context_changed,
            )
            log_event(
                "STARTUP_RECONCILIATION",
                request_id=request_id,
                phase="complete",
                **final_report,
            )
            return final_report
    except TimeoutError:
        log_ingestion_trace(
            request_id=request_id,
            operation_type="document_sync_lock_skipped",
            source="system_sync",
            insert_skipped=True,
        )
        report.update({"status": "skipped", "completed": False})
        return set_last_document_sync_report(report)
