import logging
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.db import SessionLocal
from backend.models import Document
from backend.services.document_ingestion_runtime import (
    log_ingestion_trace,
    multi_resource_lock,
    new_ingestion_request_id,
)
from backend.services.document_runtime_cache import (
    invalidate_document_runtime_cache,
    refresh_document_runtime_cache,
)
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
)

logger = logging.getLogger(__name__)
_UNSET = object()


def _utcnow():
    return datetime.now(timezone.utc)


def _normalize_optional_string(value, *, max_length: int | None = None) -> str | None:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    if max_length is not None:
        return normalized[:max_length]
    return normalized


def _normalize_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return None


def _normalize_document_scope(
    document_type: str | None,
    *,
    scope: str | None = None,
    bucket_type: str | None = None,
) -> tuple[str, str, str]:
    normalized_document_type = str(document_type or "").strip().lower()
    if normalized_document_type not in {"policy", "user_upload"}:
        normalized_document_type = "policy"

    normalized_scope = str(scope or "").strip().lower()
    if normalized_scope not in {"company", "personal"}:
        normalized_scope = "company" if normalized_document_type == "policy" else "personal"

    normalized_bucket_type = str(bucket_type or "").strip().lower()
    if normalized_bucket_type not in {"company", "personal"}:
        normalized_bucket_type = normalized_scope

    return normalized_document_type, normalized_scope, normalized_bucket_type


def get_document_by_filename(filename: str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        return (
            session.query(Document)
            .filter(Document.filename == filename)
            .order_by(Document.id.desc())
            .first()
        )
    finally:
        if owns_session:
            session.close()


def get_document_by_id(document_id: int | str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        normalized_id = _normalize_int(document_id)
        if normalized_id is None:
            return None
        return session.query(Document).filter(Document.id == normalized_id).first()
    finally:
        if owns_session:
            session.close()


def get_documents_by_ids(document_ids, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        normalized_ids = []
        for document_id in document_ids or []:
            normalized_id = _normalize_int(document_id)
            if normalized_id is not None:
                normalized_ids.append(normalized_id)

        if not normalized_ids:
            return {}

        documents = session.query(Document).filter(Document.id.in_(normalized_ids)).all()
        return {str(document.id): document for document in documents}
    finally:
        if owns_session:
            session.close()


def _document_access_payload(document: Document) -> dict[str, object]:
    document_type, scope, bucket_type = _normalize_document_scope(
        getattr(document, "document_type", None),
        scope=getattr(document, "scope", None),
        bucket_type=getattr(document, "bucket_type", None),
    )
    owner_user_id = getattr(document, "owner_user_id", None) or getattr(document, "uploaded_by", None)
    uploaded_by = getattr(document, "uploaded_by", None)
    owner_id = str(owner_user_id or uploaded_by or "").strip()
    return {
        "document_id": str(getattr(document, "id", "") or "").strip(),
        "tenant_id": str(getattr(document, "tenant_id", None) or "default").strip() or "default",
        "scope": scope,
        "bucket_type": bucket_type,
        "document_type": document_type,
        "storage_backend": str(getattr(document, "storage_backend", None) or "").strip().lower(),
        "document_hash": str(getattr(document, "document_hash", None) or "").strip(),
        "upload_status": str(getattr(document, "upload_status", None) or "").strip().lower(),
        "owner_id": owner_id,
        "owner_user_id": str(owner_user_id or "").strip(),
        "uploaded_by": str(uploaded_by or "").strip(),
        "access_level": "company" if scope == "company" else "owner",
        "embedding_status": str(getattr(document, "embedding_status", "") or "").strip(),
    }


def get_access_level(document_id: int | str, db: Session | None = None) -> dict[str, object] | None:
    document = get_document_by_id(document_id, db=db)
    if document is None:
        return None
    return _document_access_payload(document)


def get_access_levels(document_ids, db: Session | None = None) -> dict[str, dict[str, object]]:
    owns_session = db is None
    session = db or SessionLocal()

    try:
        documents = get_documents_by_ids(document_ids, db=session)
        access_map = {
            str(document_id): _document_access_payload(document)
            for document_id, document in documents.items()
        }
        local_hashes = {
            str(access.get("document_hash") or "").strip()
            for access in access_map.values()
            if str(access.get("storage_backend") or "").strip().lower() == "local"
            and str(access.get("document_hash") or "").strip()
        }
        if local_hashes:
            supabase_rows = (
                session.query(Document.id, Document.document_hash)
                .filter(
                    Document.document_hash.in_(local_hashes),
                    Document.storage_backend == "supabase",
                    Document.document_type == "policy",
                )
                .all()
            )
            canonical_by_hash = {
                str(document_hash or "").strip(): str(document_id)
                for document_id, document_hash in supabase_rows
                if str(document_hash or "").strip()
            }
            for access in access_map.values():
                document_hash = str(access.get("document_hash") or "").strip()
                shadowed_by = canonical_by_hash.get(document_hash)
                if shadowed_by and str(access.get("storage_backend") or "").strip().lower() == "local":
                    access["shadowed_by_supabase_document_id"] = shadowed_by
        return access_map
    finally:
        if owns_session:
            session.close()


def document_access_allowed(
    access: dict[str, object] | None,
    *,
    user_id: int | str,
    user_role: str = "",
    scope: str = "company",
    requested_document_id: str = "",
    tenant_id: str = "default",
) -> bool:
    if not access:
        return False

    normalized_tenant = str(tenant_id or "default").strip() or "default"
    document_tenant = str(access.get("tenant_id") or "default").strip() or "default"
    if normalized_tenant and document_tenant and normalized_tenant != document_tenant:
        return False

    if (
        str(access.get("storage_backend") or "").strip().lower() == "local"
        and str(access.get("shadowed_by_supabase_document_id") or "").strip()
    ):
        return False

    normalized_scope = str(scope or "company").strip().lower()
    document_scope = str(access.get("scope") or "").strip().lower()
    document_id = str(access.get("document_id") or "").strip()
    normalized_requested_document_id = str(requested_document_id or "").strip()
    normalized_user_id = str(user_id or "").strip()
    owner_ids = {
        str(access.get("owner_id") or "").strip(),
        str(access.get("owner_user_id") or "").strip(),
        str(access.get("uploaded_by") or "").strip(),
    }
    owner_ids.discard("")

    if normalized_requested_document_id and document_id != normalized_requested_document_id:
        return False

    if normalized_scope == "personal":
        return document_scope == "personal" and bool(normalized_user_id and normalized_user_id in owner_ids)
    if normalized_scope == "company":
        return document_scope == "company"
    if normalized_scope == "hybrid":
        return document_scope == "company" or (
            document_scope == "personal" and bool(normalized_user_id and normalized_user_id in owner_ids)
        )
    if normalized_scope == "my-document":
        if document_scope == "company":
            return bool(normalized_requested_document_id and document_id == normalized_requested_document_id)
        return bool(
            normalized_requested_document_id
            and document_id == normalized_requested_document_id
            and normalized_user_id
            and normalized_user_id in owner_ids
        )

    return document_scope == "company" or (
        document_scope == "personal" and bool(normalized_user_id and normalized_user_id in owner_ids)
    )


def get_document_by_original_filename(original_filename: str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        return (
            session.query(Document)
            .filter(Document.original_filename == original_filename)
            .order_by(Document.id.desc())
            .first()
        )
    finally:
        if owns_session:
            session.close()


def get_document_by_hash(
    document_hash: str,
    *,
    tenant_id: str = "default",
    document_type: str | None = None,
    scope: str | None = None,
    owner_user_id: int | str | None = None,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        normalized_hash = _normalize_optional_string(document_hash, max_length=64)
        if not normalized_hash:
            return None

        query = session.query(Document).filter(
            Document.document_hash == normalized_hash,
            Document.tenant_id == (str(tenant_id or "default").strip() or "default"),
        )
        if document_type:
            query = query.filter(Document.document_type == str(document_type).strip().lower())
        if scope:
            query = query.filter(Document.scope == str(scope).strip().lower())
        if owner_user_id is not None:
            query = query.filter(Document.owner_user_id == _normalize_int(owner_user_id))
        return query.order_by(Document.id.asc()).first()
    finally:
        if owns_session:
            session.close()


def get_document_by_storage_fingerprint(
    storage_fingerprint: str,
    *,
    tenant_id: str = "default",
    document_type: str | None = None,
    scope: str | None = None,
    owner_user_id: int | str | None = None,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        normalized_fingerprint = _normalize_optional_string(storage_fingerprint, max_length=128)
        if not normalized_fingerprint:
            return None

        query = session.query(Document).filter(
            Document.storage_fingerprint == normalized_fingerprint,
            Document.tenant_id == (str(tenant_id or "default").strip() or "default"),
        )
        if document_type:
            query = query.filter(Document.document_type == str(document_type).strip().lower())
        if scope:
            query = query.filter(Document.scope == str(scope).strip().lower())
        if owner_user_id is not None:
            query = query.filter(Document.owner_user_id == _normalize_int(owner_user_id))
        return query.order_by(Document.id.asc()).first()
    finally:
        if owns_session:
            session.close()


def upsert_document(
    *,
    filename: str,
    original_filename: str,
    url: str | None,
    storage_backend: str,
    local_source_path: str | None = None,
    storage_path: str | None = None,
    embedding_status: str = DOCUMENT_STATUS_INDEXING,
    uploaded_by: int | None = None,
    owner_user_id: int | None = None,
    document_type: str = "policy",
    scope: str | None = None,
    bucket_type: str | None = None,
    upload_status: str = "uploaded",
    file_size: int = 0,
    mime_type: str | None = "application/pdf",
    embedding_model: str | None = None,
    embedding_version: str | None = None,
    vector_collection: str | None = None,
    document_hash: str | None = None,
    storage_fingerprint: str | None = None,
    metadata_version: str | None = "v9",
    tenant_id: str = "default",
    request_id: str | None = None,
    source: str = "document_service",
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()
    trace_request_id = str(request_id or new_ingestion_request_id())

    try:
        normalized_url = str(url or "").strip()
        normalized_tenant_id = str(tenant_id or "default").strip() or "default"
        normalized_storage_backend = str(storage_backend or "local").strip().lower() or "local"
        normalized_document_type, normalized_scope, normalized_bucket_type = _normalize_document_scope(
            document_type,
            scope=scope,
            bucket_type=bucket_type,
        )
        normalized_upload_status = str(upload_status or "uploaded").strip().lower() or "uploaded"
        normalized_document_hash = _normalize_optional_string(document_hash, max_length=64)
        normalized_storage_fingerprint = _normalize_optional_string(
            storage_fingerprint or storage_path or local_source_path or filename,
            max_length=128,
        )
        normalized_owner_user_id = _normalize_int(owner_user_id)
        normalized_uploaded_by = _normalize_int(uploaded_by)
        if normalized_scope == "company":
            normalized_owner_user_id = None
        elif normalized_owner_user_id is None:
            normalized_owner_user_id = normalized_uploaded_by

        lock_resources = [filename]
        if normalized_document_hash:
            lock_resources.append(normalized_document_hash)
        if normalized_storage_fingerprint:
            lock_resources.append(normalized_storage_fingerprint)

        with multi_resource_lock(
            scope="document-registration",
            resources=lock_resources,
            timeout_seconds=10.0,
            session=session,
        ):
            existing_document = (
                session.query(Document)
                .filter(Document.filename == filename)
                .first()
            )
            hash_match = None
            if normalized_document_hash:
                hash_match = (
                    session.query(Document)
                    .filter(
                        Document.document_hash == normalized_document_hash,
                        Document.tenant_id == normalized_tenant_id,
                        Document.document_type == normalized_document_type,
                        Document.scope == normalized_scope,
                        Document.owner_user_id == normalized_owner_user_id,
                    )
                    .order_by(Document.id.asc())
                    .first()
                )
            fingerprint_match = None
            if normalized_storage_fingerprint:
                fingerprint_match = (
                    session.query(Document)
                    .filter(
                        Document.storage_fingerprint == normalized_storage_fingerprint,
                        Document.tenant_id == normalized_tenant_id,
                        Document.document_type == normalized_document_type,
                        Document.scope == normalized_scope,
                        Document.owner_user_id == normalized_owner_user_id,
                    )
                    .order_by(Document.id.asc())
                    .first()
                )

            canonical_match = existing_document or hash_match or fingerprint_match
            if canonical_match is not None and getattr(canonical_match, "filename", None) != filename:
                if not canonical_match.document_hash and normalized_document_hash:
                    canonical_match.document_hash = normalized_document_hash
                if not canonical_match.storage_fingerprint and normalized_storage_fingerprint:
                    canonical_match.storage_fingerprint = normalized_storage_fingerprint
                if not canonical_match.embedding_version and embedding_version:
                    canonical_match.embedding_version = _normalize_optional_string(embedding_version, max_length=128)
                if not canonical_match.vector_collection and vector_collection:
                    canonical_match.vector_collection = _normalize_optional_string(vector_collection, max_length=255)
                if canonical_match.upload_status != "verified":
                    canonical_match.upload_status = "verified"
                log_ingestion_trace(
                    request_id=trace_request_id,
                    document_id=str(getattr(canonical_match, "id", "") or ""),
                    filename=str(getattr(canonical_match, "filename", "") or ""),
                    document_hash=normalized_document_hash or "",
                    operation_type="document_duplicate_registration_skipped",
                    source=source,
                    existing_doc_found=True,
                    insert_attempted=True,
                    insert_skipped=True,
                    hash_match_document_id=str(getattr(hash_match, "id", "") or ""),
                    hash_match_filename=str(getattr(hash_match, "filename", "") or ""),
                    storage_fingerprint=normalized_storage_fingerprint or "",
                    fingerprint_match_document_id=str(getattr(fingerprint_match, "id", "") or ""),
                )
                from backend.rag.logging_utils import log_event

                log_event(
                    "DUPLICATE_SKIP",
                    document_id=str(getattr(canonical_match, "id", "") or ""),
                    document_hash=normalized_document_hash or "",
                    duplicate_filename=filename,
                    canonical_filename=str(getattr(canonical_match, "filename", "") or ""),
                    storage_fingerprint=normalized_storage_fingerprint or "",
                    reason="mysql_hash_or_fingerprint_match",
                    stage="document_registry_upsert",
                )
                log_event(
                    "EMBEDDING_SKIPPED_DUPLICATE",
                    document_id=str(getattr(canonical_match, "id", "") or ""),
                    document_hash=normalized_document_hash or "",
                    duplicate_filename=filename,
                    canonical_filename=str(getattr(canonical_match, "filename", "") or ""),
                    reason="mysql_hash_or_fingerprint_match",
                )
                if owns_session:
                    session.commit()
                    session.refresh(canonical_match)
                    refresh_document_runtime_cache()
                else:
                    invalidate_document_runtime_cache()
                return canonical_match

            session.execute(
                text(
                    "INSERT INTO policy_documents ("
                    "filename, original_filename, supabase_url, storage_backend, storage_path, local_source_path, "
                    "uploaded_by, owner_user_id, document_type, scope, bucket_type, upload_status, "
                    "file_size, mime_type, embedding_status, chunk_count, embedding_model, embedding_version, "
                    "vector_collection, tenant_id, document_hash, storage_fingerprint, metadata_version"
                    ") VALUES ("
                    ":filename, :original_filename, :url, :storage_backend, :storage_path, :local_source_path, "
                    ":uploaded_by, :owner_user_id, :document_type, :scope, :bucket_type, :upload_status, "
                    ":file_size, :mime_type, :embedding_status, 0, :embedding_model, :embedding_version, "
                    ":vector_collection, :tenant_id, :document_hash, :storage_fingerprint, :metadata_version"
                    ") "
                    "ON DUPLICATE KEY UPDATE "
                    "id = LAST_INSERT_ID(id), "
                    "original_filename = VALUES(original_filename), "
                    "supabase_url = VALUES(supabase_url), "
                    "storage_backend = VALUES(storage_backend), "
                    "storage_path = COALESCE(VALUES(storage_path), storage_path), "
                    "local_source_path = COALESCE(VALUES(local_source_path), local_source_path), "
                    "uploaded_by = COALESCE(VALUES(uploaded_by), uploaded_by), "
                    "owner_user_id = COALESCE(VALUES(owner_user_id), owner_user_id), "
                    "document_type = VALUES(document_type), "
                    "scope = VALUES(scope), "
                    "bucket_type = VALUES(bucket_type), "
                    "upload_status = VALUES(upload_status), "
                    "file_size = VALUES(file_size), "
                    "mime_type = COALESCE(VALUES(mime_type), mime_type), "
                    "embedding_status = VALUES(embedding_status), "
                    "embedding_model = COALESCE(VALUES(embedding_model), embedding_model), "
                    "embedding_version = COALESCE(VALUES(embedding_version), embedding_version), "
                    "vector_collection = COALESCE(VALUES(vector_collection), vector_collection), "
                    "tenant_id = COALESCE(VALUES(tenant_id), tenant_id), "
                    "document_hash = COALESCE(VALUES(document_hash), document_hash), "
                    "storage_fingerprint = COALESCE(VALUES(storage_fingerprint), storage_fingerprint), "
                    "metadata_version = COALESCE(VALUES(metadata_version), metadata_version)"
                ),
                {
                    "filename": filename,
                    "original_filename": original_filename,
                    "url": normalized_url,
                    "storage_backend": normalized_storage_backend,
                    "storage_path": _normalize_optional_string(storage_path, max_length=1024),
                    "local_source_path": _normalize_optional_string(local_source_path, max_length=1024),
                    "uploaded_by": normalized_uploaded_by,
                    "owner_user_id": normalized_owner_user_id,
                    "document_type": normalized_document_type,
                    "scope": normalized_scope,
                    "bucket_type": normalized_bucket_type,
                    "upload_status": normalized_upload_status,
                    "file_size": int(file_size or 0),
                    "mime_type": _normalize_optional_string(mime_type, max_length=255) or "application/pdf",
                    "embedding_status": normalize_document_status(embedding_status),
                    "embedding_model": _normalize_optional_string(embedding_model, max_length=255),
                    "embedding_version": _normalize_optional_string(embedding_version, max_length=128),
                    "vector_collection": _normalize_optional_string(vector_collection, max_length=255),
                    "tenant_id": normalized_tenant_id,
                    "document_hash": normalized_document_hash,
                    "storage_fingerprint": normalized_storage_fingerprint,
                    "metadata_version": _normalize_optional_string(metadata_version, max_length=32) or "v9",
                },
            )
            document_id = session.execute(text("SELECT LAST_INSERT_ID()")).scalar()
            document = session.query(Document).filter(Document.id == int(document_id)).first()
            if document is None:
                raise RuntimeError(f"Document upsert did not return a row for {filename}")

            log_ingestion_trace(
                request_id=trace_request_id,
                document_id=str(getattr(document, "id", "") or ""),
                filename=filename,
                document_hash=normalized_document_hash or "",
                operation_type="document_upsert",
                source=source,
                existing_doc_found=existing_document is not None,
                insert_attempted=True,
                insert_skipped=existing_document is not None,
                hash_match_document_id=str(getattr(hash_match, "id", "") or ""),
                hash_match_filename=str(getattr(hash_match, "filename", "") or ""),
                storage_fingerprint=normalized_storage_fingerprint or "",
                fingerprint_match_document_id=str(getattr(fingerprint_match, "id", "") or ""),
            )

        if owns_session:
            session.commit()
            session.refresh(document)
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()
        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not upsert document metadata for %s", filename)
        raise
    finally:
        if owns_session:
            session.close()


def update_document_record(
    document_id: int | str,
    *,
    filename=_UNSET,
    original_filename=_UNSET,
    url=_UNSET,
    storage_backend=_UNSET,
    storage_path=_UNSET,
    local_source_path=_UNSET,
    embedding_status=_UNSET,
    uploaded_by=_UNSET,
    owner_user_id=_UNSET,
    document_type=_UNSET,
    scope=_UNSET,
    bucket_type=_UNSET,
    upload_status=_UNSET,
    file_size=_UNSET,
    mime_type=_UNSET,
    chunk_count=_UNSET,
    embedding_model=_UNSET,
    embedding_version=_UNSET,
    vector_collection=_UNSET,
    document_hash=_UNSET,
    storage_fingerprint=_UNSET,
    metadata_version=_UNSET,
    tenant_id=_UNSET,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        document = get_document_by_id(document_id, db=session)
        if document is None:
            return None

        if filename is not _UNSET:
            document.filename = filename
        if original_filename is not _UNSET:
            document.original_filename = original_filename
        if url is not _UNSET:
            document.url = str(url or "").strip()
        if storage_backend is not _UNSET:
            document.storage_backend = str(storage_backend or "").strip().lower() or document.storage_backend or "local"
        if storage_path is not _UNSET:
            document.storage_path = _normalize_optional_string(storage_path, max_length=1024)
        if local_source_path is not _UNSET:
            document.local_source_path = _normalize_optional_string(local_source_path, max_length=1024)
        if embedding_status is not _UNSET:
            document.embedding_status = normalize_document_status(embedding_status)
            document.last_processed = _utcnow()
        if uploaded_by is not _UNSET:
            document.uploaded_by = _normalize_int(uploaded_by)
        if owner_user_id is not _UNSET:
            document.owner_user_id = _normalize_int(owner_user_id)
        if document_type is not _UNSET:
            document.document_type = _normalize_document_scope(
                document_type,
                scope=(scope if scope is not _UNSET else document.scope),
                bucket_type=(bucket_type if bucket_type is not _UNSET else document.bucket_type),
            )[0]
        if scope is not _UNSET:
            document.scope = _normalize_document_scope(
                document_type if document_type is not _UNSET else document.document_type,
                scope=scope,
                bucket_type=document.bucket_type,
            )[1]
        if bucket_type is not _UNSET:
            document.bucket_type = _normalize_document_scope(
                document_type if document_type is not _UNSET else document.document_type,
                scope=document.scope,
                bucket_type=bucket_type,
            )[2]
        if upload_status is not _UNSET:
            document.upload_status = str(upload_status or "").strip().lower() or document.upload_status
        if file_size is not _UNSET:
            document.file_size = int(file_size or 0)
        if mime_type is not _UNSET:
            document.mime_type = _normalize_optional_string(mime_type, max_length=255) or "application/pdf"
        if chunk_count is not _UNSET:
            document.chunk_count = int(chunk_count or 0)
        if embedding_model is not _UNSET:
            document.embedding_model = _normalize_optional_string(embedding_model, max_length=255)
        if embedding_version is not _UNSET:
            document.embedding_version = _normalize_optional_string(embedding_version, max_length=128)
        if vector_collection is not _UNSET:
            document.vector_collection = _normalize_optional_string(vector_collection, max_length=255)
        if document_hash is not _UNSET:
            document.document_hash = _normalize_optional_string(document_hash, max_length=64)
        if storage_fingerprint is not _UNSET:
            document.storage_fingerprint = _normalize_optional_string(storage_fingerprint, max_length=128)
        if metadata_version is not _UNSET:
            document.metadata_version = _normalize_optional_string(metadata_version, max_length=32) or "v9"
        if tenant_id is not _UNSET:
            document.tenant_id = str(tenant_id or "default").strip() or "default"

        if owns_session:
            session.commit()
            session.refresh(document)
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()
        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not update document metadata for %s", document_id)
        raise
    finally:
        if owns_session:
            session.close()


def delete_document_record(document_id: int | str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        document = get_document_by_id(document_id, db=session)
        if document is None:
            return None

        session.delete(document)
        if owns_session:
            session.commit()
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()
        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not delete document %s", document_id)
        raise
    finally:
        if owns_session:
            session.close()


def list_documents_for_processing(*, statuses: list[str] | None = None, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        query = session.query(Document)
        if statuses:
            query = query.filter(
                Document.embedding_status.in_(
                    [normalize_document_status(status) for status in statuses]
                )
            )
        else:
            query = query.filter(Document.embedding_status == DOCUMENT_STATUS_ACTIVE)
        return query.order_by(Document.upload_date.asc(), Document.id.asc()).all()
    finally:
        if owns_session:
            session.close()


def update_embedding_result(
    filename: str,
    *,
    embedding_status: str,
    chunk_count: int | None = None,
    embedding_model: str | None = None,
    embedding_version: str | None = None,
    vector_collection: str | None = None,
    upload_status: str | None = None,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        document = session.query(Document).filter(Document.filename == filename).first()
        if document is None:
            return None

        document.embedding_status = normalize_document_status(embedding_status)
        document.last_processed = _utcnow()
        if chunk_count is not None:
            document.chunk_count = int(chunk_count or 0)
        if embedding_model is not None:
            document.embedding_model = _normalize_optional_string(embedding_model, max_length=255)
        if embedding_version is not None:
            document.embedding_version = _normalize_optional_string(embedding_version, max_length=128)
        if vector_collection is not None:
            document.vector_collection = _normalize_optional_string(vector_collection, max_length=255)
        if upload_status is not None:
            document.upload_status = str(upload_status or "").strip().lower() or document.upload_status

        if owns_session:
            session.commit()
            session.refresh(document)
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()
        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not update embedding status for %s", filename)
        raise
    finally:
        if owns_session:
            session.close()


def sync_embedding_results(chunk_counts: dict[str, int], failed_filenames: set[str]):
    with SessionLocal() as session:
        try:
            now = _utcnow()
            all_filenames = set(chunk_counts) | set(failed_filenames)
            if not all_filenames:
                return

            documents = session.query(Document).filter(Document.filename.in_(all_filenames)).all()
            for document in documents:
                document.last_processed = now
                if document.filename in failed_filenames:
                    document.embedding_status = DOCUMENT_STATUS_FAILED
                    document.chunk_count = 0
                    continue

                document.embedding_status = DOCUMENT_STATUS_ACTIVE
                document.chunk_count = int(chunk_counts.get(document.filename, 0) or 0)
                if not document.vector_collection:
                    import os as _os

                    document.vector_collection = _os.getenv("QDRANT_COLLECTION_NAME", "documents")
            session.commit()
            refresh_document_runtime_cache()
        except Exception:
            session.rollback()
            logger.exception("Could not sync embedding metadata.")
            raise


def has_pending_documents():
    with SessionLocal() as session:
        return (
            session.query(Document)
            .filter(Document.embedding_status == DOCUMENT_STATUS_INDEXING)
            .first()
            is not None
        )
