from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from sqlalchemy.orm import Session

from backend.core import (
    get_policy_chunks,
    log_event,
    serialize_document,
)
from backend.core.rag import bump_vector_cache_version
from backend.db import get_db
from backend.models import Document, User
from backend.pdf_utils import TEMP_PROCESSING_DIR, store_uploaded_pdf
from backend.services.document_ingestion_runtime import new_ingestion_request_id
from backend.services.document_loader import cleanup_file
from backend.services.document_sync_service import (
    schedule_document_embedding,
    synchronized_delete_document,
    synchronized_reindex_document,
    synchronized_update_document,
)
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import update_embedding_result
from backend.services.document_status import DOCUMENT_STATUS_DELETED, DOCUMENT_STATUS_INDEXING, public_document_status
from backend.services.storage_adapter import delete_document_asset
from backend.services.storage_sync_service import canonical_document_storage_path
from backend.services.supabase_storage import (
    _get_client,
    _resolve_public_url,
    _resolve_signed_url,
    get_cached_pdf_list,
    has_cached_pdf_list,
)
from backend.services.vector_context import register_document_context

from .auth import get_current_user, resolve_portal_role
from .common import (
    DocumentActionPayload,
    action_error,
    action_payload,
    api_payload,
    authorized_document,
    can_manage_document,
    cleanup_failed_upload,
)
from .query_cache import cached_poll_response, invalidate_response_caches

router = APIRouter(tags=["documents"])


def _serialize_with_source_type(document: Document) -> dict:
    """Extend the base document serialization with source_type and visibility fields."""
    data = serialize_document(document)
    is_company = (document.document_type or "") == "policy"
    data["source_type"] = "company" if is_company else "personal"
    data["visibility"] = "company" if is_company else "private"
    data["scope"] = getattr(document, "scope", None) or ("company" if is_company else "personal")
    data["bucket_type"] = getattr(document, "bucket_type", None) or data["scope"]
    data["upload_status"] = getattr(document, "upload_status", None) or "uploaded"
    return data


def _inline_pdf_response(file_path: str, display_name: str) -> FileResponse:
    return FileResponse(
        file_path,
        media_type="application/pdf",
        filename=display_name,
        headers={"Content-Disposition": f'inline; filename="{display_name}"'},
    )


def _cached_supabase_object_exists(storage_path: str) -> bool | None:
    normalized_path = str(storage_path or "").strip().replace("\\", "/")
    if not normalized_path or not has_cached_pdf_list():
        return None
    target_name = Path(normalized_path).name
    for item in get_cached_pdf_list():
        item_name = ""
        if isinstance(item, dict):
            item_name = str(item.get("path") or item.get("name") or item.get("filename") or item.get("Key") or "")
        else:
            item_name = str(getattr(item, "path", None) or getattr(item, "name", None) or item or "")
        if Path(item_name).name == target_name:
            return True
    return False



@router.get("/documents")
def list_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user_role = resolve_portal_role(current_user)

    def build_documents_payload():
        query = db.query(Document)
        query = query.filter((Document.document_type == "policy") | (Document.uploaded_by == current_user.id))
        documents = query.order_by(Document.upload_date.desc(), Document.id.desc()).all()
        return api_payload(
            data={"documents": [_serialize_with_source_type(document) for document in documents]}
        )

    return cached_poll_response(endpoint="/documents", user_id=current_user.id, user_role=user_role, builder=build_documents_payload)


@router.get("/documents/company")
def list_company_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Return company-wide (policy) documents. All authenticated users can list."""
    documents = (
        db.query(Document)
        .filter(Document.document_type == "policy")
        .order_by(Document.upload_date.desc(), Document.id.desc())
        .all()
    )
    return api_payload(data={"documents": [_serialize_with_source_type(d) for d in documents]})


@router.get("/documents/personal")
def list_personal_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Return only the current user's personal (user_upload) documents."""
    documents = (
        db.query(Document)
        .filter(
            Document.document_type == "user_upload",
            Document.uploaded_by == current_user.id,
        )
        .order_by(Document.upload_date.desc(), Document.id.desc())
        .all()
    )
    return api_payload(data={"documents": [_serialize_with_source_type(d) for d in documents]})


@router.post("/documents/delete")
def delete_document_action(data: DocumentActionPayload | None = None, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resolved_document_id = data.resolved_document_id if data else None
    if resolved_document_id is None:
        return action_error(400, "Valid document ID is required.")
    document, error = authorized_document(str(resolved_document_id), current_user, db)
    if error:
        return error

    serialized = serialize_document(document)
    try:
        delete_result = synchronized_delete_document(document.id)
        warnings = delete_result.get("warnings", []) if isinstance(delete_result, dict) else []
        invalidate_response_caches()
        serialized["embedding_status"] = public_document_status(DOCUMENT_STATUS_DELETED)
        serialized["chunk_count"] = 0
        return action_payload(
            True,
            "Document deleted successfully." if not warnings else "Document deleted with cleanup warnings.",
            document_id=str(document.id),
            document=serialized,
            warnings=warnings,
        )
    except Exception as exc:
        db.rollback()
        return action_error(500, f"Failed to delete document: {exc}")


@router.post("/documents/reindex")
def reindex_document_action(data: DocumentActionPayload | None = None, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resolved_document_id = data.resolved_document_id if data else None
    if resolved_document_id is None:
        return action_error(400, "Valid document ID is required.")
    document, error = authorized_document(str(resolved_document_id), current_user, db)
    if error:
        return error

    try:
        request_id = new_ingestion_request_id()
        update_embedding_result(
            document.filename,
            embedding_status=DOCUMENT_STATUS_INDEXING,
            chunk_count=0,
            db=db,
        )
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document)
        bump_vector_cache_version()
        invalidate_response_caches()
        synchronized_reindex_document(
            document_id=document.id,
            user_id=current_user.id,
            request_id=request_id,
            source="documents_reindex",
        )
        return action_payload(True, "Document reindex started successfully.", document=serialize_document(document))
    except Exception as exc:
        db.rollback()
        return action_error(500, f"Failed to start document reindex: {exc}")


@router.post("/documents/update")
async def update_document_action(
    document_id: str = Form(...),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document, error = authorized_document(document_id, current_user, db)
    if error:
        return error
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return action_error(400, "Only PDF uploads are supported.")

    file_bytes = await file.read()
    previous_document_state = {
        "filename": document.filename,
        "storage_path": getattr(document, "storage_path", None) or document.filename,
        "local_source_path": document.local_source_path,
        "storage_backend": document.storage_backend,
    }
    request_id = new_ingestion_request_id()

    try:
        stored_document = store_uploaded_pdf(file.filename, file_bytes)
    except ValueError as exc:
        return action_error(400, str(exc))
    except Exception as exc:
        return action_error(500, f"Failed to store replacement PDF: {exc}")

    try:
        synchronized_update_document(
            document.id,
            stored_document=stored_document,
            file_bytes=file_bytes,
            current_user=current_user,
            request_id=request_id,
            db=db,
        )
        register_document_context(
            document.id,
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            document_scope=document.document_type,
            user_id=document.uploaded_by if document.document_type != "policy" else None,
        )
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document)
        bump_vector_cache_version()
        invalidate_response_caches()
    except Exception as exc:
        db.rollback()
        cleanup_failed_upload(stored_document)
        return action_error(500, f"Failed to update document metadata: {exc}")

    try:
        if previous_document_state["local_source_path"] and previous_document_state["local_source_path"] != document.local_source_path:
            cleanup_file(previous_document_state["local_source_path"])
        if previous_document_state["filename"] and previous_document_state["filename"] != document.filename:
            delete_document_asset(storage_backend=previous_document_state["storage_backend"] or "local", file_name=previous_document_state["filename"])
    except Exception:
        pass

    get_policy_chunks.cache_clear()
    schedule_document_embedding(
        document_record=document,
        stored_document=stored_document,
        current_user=current_user,
        file_bytes=file_bytes,
        request_id=request_id,
        source="documents_update",
    )
    log_event(
        "document_update_requested",
        user_id=current_user.id,
        role=resolve_portal_role(current_user),
        document_id=document.id,
        filename=document.filename,
        document_type=document.document_type,
        request_id=request_id,
    )
    return action_payload(True, "Document update started successfully.", document=serialize_document(document))


@router.get("/documents/{document_id}/file")
def resolve_document_file(document_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not str(document_id).strip().isdigit():
        raise HTTPException(status_code=404, detail="Document not found.")

    document = db.query(Document).filter(Document.id == int(str(document_id).strip())).first()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not ((document.document_type or "") == "policy" or can_manage_document(current_user, document)):
        raise HTTPException(status_code=403, detail="You do not have access to this document.")

    display_name = document.original_filename or Path(str(document.filename or "")).name or "document.pdf"
    storage_backend = str(document.storage_backend or "local").strip().lower() or "local"
    storage_path = canonical_document_storage_path(document)
    local_candidates = [str(document.local_source_path or "").strip()]
    local_candidates.append(storage_path)
    local_candidates.append(str(TEMP_PROCESSING_DIR / Path(str(document.filename or "")).name))
    for candidate in local_candidates:
        if not candidate:
            continue
        candidate_path = Path(candidate)
        if candidate_path.exists():
            return _inline_pdf_response(str(candidate_path), display_name)

    if storage_path and storage_backend == "supabase":
        cached_exists = _cached_supabase_object_exists(storage_path)
        if cached_exists is False:
            log_event(
                "STORAGE_RESOLUTION",
                document_id=document_id,
                storage_backend=storage_backend,
                storage_path=storage_path,
                strategy="cached_supabase_missing",
            )
        else:
            try:
                client = _get_client()
                generated_url = _resolve_signed_url(client, storage_path) or _resolve_public_url(client, storage_path)
                if generated_url:
                    log_event(
                        "STORAGE_RESOLUTION",
                        document_id=document_id,
                        filename=document.filename,
                        storage_path=storage_path,
                        storage_backend=document.storage_backend or "supabase",
                        strategy="supabase_signed_redirect",
                    )
                    return RedirectResponse(
                        url=generated_url,
                        headers={"Content-Disposition": "inline"},
                    )
            except Exception as preview_exc:
                log_event(
                    "PDF_PREVIEW_FALLBACK_FAILED",
                    document_id=document_id,
                    filename=document.filename,
                    storage_path=storage_path,
                    storage_backend=document.storage_backend or "supabase",
                    detail=str(preview_exc),
                )

    if document.url:
        return RedirectResponse(
            url=document.url,
            headers={"Content-Disposition": "inline"},
        )

    raise HTTPException(status_code=404, detail="Document file is unavailable.")
