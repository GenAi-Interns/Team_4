import hashlib
import os


def compute_checksum(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes or b"").hexdigest()


def current_embedding_version() -> str:
    return str(
        os.getenv("EMBEDDING_VERSION")
        or os.getenv("EMBEDDING_MODEL_NAME")
        or "sentence-transformers/all-MiniLM-L6-v2"
    ).strip()


def normalize_chunk_scope(document_type: str, scope: str) -> tuple[str, str]:
    normalized_document_type = str(document_type or "").strip().lower()
    normalized_scope = str(scope or "").strip().lower()
    if normalized_document_type not in {"policy", "user_upload"}:
        normalized_document_type = "user_upload" if normalized_scope == "personal" else "policy"
    if normalized_scope not in {"company", "personal"}:
        normalized_scope = "company" if normalized_document_type == "policy" else "personal"

    return normalized_document_type, normalized_scope


def canonical_chunk_metadata(
    *,
    document_record,
    source_name: str = "",
    original_filename: str = "",
    page_number: int | None = None,
    chunk_index: int | None = None,
    extra: dict | None = None,
) -> dict[str, object]:
    extra = dict(extra or {})
    normalized_document_type, normalized_scope = normalize_chunk_scope(
        getattr(document_record, "document_type", None),
        getattr(document_record, "scope", None),
    )
    owner_user_id = getattr(document_record, "owner_user_id", None) or getattr(document_record, "uploaded_by", None)
    uploaded_by = getattr(document_record, "uploaded_by", None)
    owner_id = str(owner_user_id or uploaded_by or "0").strip()
    visibility = "company" if normalized_scope == "company" else "private"
    embedding_version = str(
        getattr(document_record, "embedding_version", None)
        or getattr(document_record, "embedding_model", None)
        or current_embedding_version()
    ).strip()
    created_at = (
        getattr(document_record, "upload_date", None)
        or getattr(document_record, "created_at", None)
        or "1970-01-01T00:00:00+00:00"
    )

    canonical = {
        "document_id": str(getattr(document_record, "id", "") or "").strip(),
        "tenant_id": str(getattr(document_record, "tenant_id", None) or "default").strip() or "default",
        "scope": normalized_scope,
        "visibility": visibility,
        "bucket_type": str(getattr(document_record, "bucket_type", None) or normalized_scope).strip().lower(),
        "document_type": normalized_document_type,
        "owner_id": owner_id,
        "owner_user_id": str(owner_user_id or owner_id).strip(),
        "uploaded_by": str(uploaded_by or owner_id).strip(),
        "source_name": str(
            source_name
            or original_filename
            or getattr(document_record, "original_filename", None)
            or getattr(document_record, "filename", None)
            or ""
        ).strip(),
        "original_filename": str(
            original_filename
            or getattr(document_record, "original_filename", None)
            or getattr(document_record, "filename", None)
            or ""
        ).strip(),
        "storage_path": str(
            getattr(document_record, "storage_path", None)
            or getattr(document_record, "filename", None)
            or getattr(document_record, "local_source_path", None)
            or ""
        ).strip(),
        "page_number": int(page_number) if isinstance(page_number, int) else None,
        "chunk_index": int(chunk_index) if isinstance(chunk_index, int) else None,
        "embedding_version": embedding_version,
        "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at or ""),
    }
    canonical.update({key: value for key, value in extra.items() if value is not None})
    return canonical
