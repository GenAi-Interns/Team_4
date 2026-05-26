from sqlalchemy.orm import Session

from backend.core.document_lifecycle import delete_document_everywhere
from backend.core.document_jobs import start_document_embedding_job, start_document_reindex_job
from backend.models import Document
from backend.services.document_ingestion_guard import compute_document_hash, detect_duplicates
from backend.services.document_service import (
    get_document_by_hash,
    get_document_by_id,
    get_document_by_storage_fingerprint,
    upsert_document,
    update_document_record,
)
from backend.services.embedding_sync_service import compute_checksum, current_embedding_version
from backend.services.storage_sync_service import (
    compute_storage_fingerprint,
    normalize_document_scope,
    normalized_storage_path,
)


def detect_existing_document(
    *,
    db: Session,
    file_bytes: bytes,
    tenant_id: str,
    document_type: str,
    scope: str = "",
    owner_user_id: int | str | None = None,
    storage_fingerprint: str = "",
):
    document_hash = compute_document_hash(file_bytes)
    direct_hash_match = get_document_by_hash(
        document_hash,
        tenant_id=tenant_id,
        document_type=document_type,
        scope=scope or None,
        owner_user_id=owner_user_id,
        db=db,
    )
    if direct_hash_match is not None:
        return {
            "duplicate": True,
            "reason": "exact_hash_match",
            "document": direct_hash_match,
            "document_hash": document_hash,
        }

    if storage_fingerprint:
        fingerprint_match = get_document_by_storage_fingerprint(
            storage_fingerprint,
            tenant_id=tenant_id,
            document_type=document_type,
            scope=scope or None,
            owner_user_id=owner_user_id,
            db=db,
        )
        if fingerprint_match is not None:
            return {
                "duplicate": True,
                "reason": "storage_fingerprint_match",
                "document": fingerprint_match,
                "document_hash": document_hash,
            }

    duplicate_result = detect_duplicates(
        session=db,
        file_bytes=file_bytes,
        document_hash=document_hash,
        tenant_id=tenant_id,
        document_type=document_type,
        scope=scope,
        owner_user_id=owner_user_id,
    )
    duplicate_document = None
    if duplicate_result.existing_document_id:
        duplicate_document = get_document_by_id(duplicate_result.existing_document_id, db=db)

    return {
        "duplicate": bool(duplicate_result.is_duplicate),
        "reason": duplicate_result.reason,
        "document": duplicate_document,
        "document_hash": document_hash,
        "similarity": float(duplicate_result.similarity or 0.0),
    }


def register_uploaded_document(
    *,
    db: Session,
    current_user,
    stored_document: dict,
    file_bytes: bytes,
    document_type: str,
    visibility: str,
    request_id: str,
    source: str = "upload",
):
    scope_settings = normalize_document_scope(
        document_type=document_type,
        visibility=visibility,
        uploaded_by=getattr(current_user, "id", None),
    )
    document_hash = compute_checksum(file_bytes)
    storage_path = normalized_storage_path(
        storage_backend=stored_document.get("storage_backend") or "local",
        stored_filename=stored_document.get("stored_filename") or "",
        local_source_path=stored_document.get("local_path") or "",
    )
    storage_fingerprint = compute_storage_fingerprint(
        file_bytes=file_bytes,
        document_hash=document_hash,
        stored_filename=stored_document.get("stored_filename") or "",
        local_source_path=stored_document.get("local_path") or "",
        storage_path=storage_path,
    )
    document_record = upsert_document(
        filename=stored_document["stored_filename"],
        original_filename=stored_document["original_filename"],
        url=stored_document.get("public_url"),
        storage_backend=stored_document.get("storage_backend") or "local",
        storage_path=storage_path,
        local_source_path=stored_document.get("local_path"),
        embedding_status="INDEXING",
        uploaded_by=getattr(current_user, "id", None),
        owner_user_id=scope_settings["owner_user_id"],
        document_type=scope_settings["document_type"],
        scope=scope_settings["scope"],
        bucket_type=scope_settings["bucket_type"],
        upload_status="uploaded",
        file_size=len(file_bytes or b""),
        mime_type="application/pdf",
        embedding_version=current_embedding_version(),
        vector_collection=None,
        document_hash=document_hash,
        storage_fingerprint=storage_fingerprint,
        metadata_version="v9",
        tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
        request_id=request_id,
        source=source,
        db=db,
    )
    return document_record, document_hash, storage_fingerprint, scope_settings


def schedule_document_embedding(
    *,
    document_record: Document,
    stored_document: dict,
    current_user,
    file_bytes: bytes,
    request_id: str,
    source: str = "upload",
):
    start_document_embedding_job(
        int(document_record.id),
        int(getattr(current_user, "id", None) or 0),
        "management" if str(document_record.document_type or "").strip().lower() == "policy" else "employee",
        stored_document,
        tenant_id=str(getattr(document_record, "tenant_id", None) or "default"),
        file_bytes=file_bytes,
        request_id=request_id,
        source=source,
    )


def synchronized_delete_document(document_id: int | str):
    return delete_document_everywhere(document_id)


def synchronized_reindex_document(*, document_id: int, user_id: int, request_id: str, source: str = "reindex"):
    start_document_reindex_job(
        int(document_id),
        user_id=int(user_id or 0),
        force=True,
        request_id=request_id,
        source=source,
    )


def synchronized_update_document(
    document_id: int | str,
    *,
    stored_document: dict,
    file_bytes: bytes,
    current_user,
    request_id: str,
    db: Session,
):
    scope_settings = normalize_document_scope(
        document_type=getattr(get_document_by_id(document_id, db=db), "document_type", None),
        uploaded_by=getattr(current_user, "id", None),
    )
    document_hash = compute_checksum(file_bytes)
    storage_path = normalized_storage_path(
        storage_backend=stored_document.get("storage_backend") or "local",
        stored_filename=stored_document.get("stored_filename") or "",
        local_source_path=stored_document.get("local_path") or "",
    )
    storage_fingerprint = compute_storage_fingerprint(
        file_bytes=file_bytes,
        document_hash=document_hash,
        stored_filename=stored_document.get("stored_filename") or "",
        local_source_path=stored_document.get("local_path") or "",
        storage_path=storage_path,
    )
    return update_document_record(
        document_id,
        filename=stored_document["stored_filename"],
        original_filename=stored_document["original_filename"],
        url=stored_document.get("public_url"),
        storage_backend=stored_document.get("storage_backend") or "local",
        storage_path=storage_path,
        local_source_path=stored_document.get("local_path"),
        embedding_status="INDEXING",
        owner_user_id=scope_settings["owner_user_id"],
        scope=scope_settings["scope"],
        bucket_type=scope_settings["bucket_type"],
        upload_status="uploaded",
        file_size=len(file_bytes or b""),
        mime_type="application/pdf",
        chunk_count=0,
        embedding_version=current_embedding_version(),
        document_hash=document_hash,
        storage_fingerprint=storage_fingerprint,
        metadata_version="v9",
        tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
        db=db,
    )
