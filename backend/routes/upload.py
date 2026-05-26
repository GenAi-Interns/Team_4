from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader
import pypdf.errors
from sqlalchemy.orm import Session

from backend.core import (
    get_llm,
    log_event,
    normalize_role,
)
from backend.core.rag import bump_vector_cache_version
from backend.db import get_db
from backend.models import User
from backend.pdf_utils import store_uploaded_pdf
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_ingestion_runtime import new_ingestion_request_id
from backend.services.document_sync_service import (
    detect_existing_document,
    register_uploaded_document,
    schedule_document_embedding,
)
from backend.services.embedding_sync_service import compute_checksum
from backend.services.storage_sync_service import compute_storage_fingerprint
from backend.services.document_service import update_embedding_result
from backend.services.document_status import DOCUMENT_STATUS_INDEXING, public_document_status
from backend.services.vector_context import register_document_context

from .auth import get_current_user, resolve_portal_role
from .common import api_payload, cleanup_failed_upload, normalize_document_mode
from .query_cache import invalidate_response_caches

router = APIRouter(tags=["upload"])


@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    document_mode: str = Form(""),
    visibility: str = Form("private"),  # "private" (personal) or "company" (shared)
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(file_bytes) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max 50MB.")
    if not file_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format.")

    user_role = normalize_role(current_user.role)
    portal_role = resolve_portal_role(current_user)
    request_id = new_ingestion_request_id()

    # Normalize visibility — only admin can upload company documents
    normalized_visibility = str(visibility or "private").strip().lower()
    if normalized_visibility not in ("private", "company"):
        normalized_visibility = "private"

    if normalized_visibility == "company" and portal_role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Only admins can upload company documents. Use visibility='private' for personal uploads.",
        )

    normalized_document_mode = normalize_document_mode(document_mode)
    # Derive document_type from visibility (not from document_mode inference)
    if normalized_visibility == "company":
        document_type = "policy"  # stored in Supabase, shared across org
    else:
        document_type = "user_upload"  # personal document
        if not getattr(current_user, "id", None):
            raise HTTPException(status_code=401, detail="Personal uploads require an authenticated user.")
    log_event(
        "UPLOAD_SCOPE_VALIDATED",
        request_id=request_id,
        user_id=current_user.id,
        role=user_role,
        portal_role=portal_role,
        visibility=normalized_visibility,
        document_type=document_type,
        scope="company" if document_type == "policy" else "personal",
    )

    preupload_document_hash = compute_checksum(file_bytes)
    storage_fingerprint = compute_storage_fingerprint(
        file_bytes=file_bytes,
        document_hash=preupload_document_hash,
        stored_filename=file.filename,
        storage_path=file.filename,
    )
    try:
        duplicate_result = detect_existing_document(
            db=db,
            file_bytes=file_bytes,
            tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
            document_type=document_type,
            scope="company" if document_type == "policy" else "personal",
            owner_user_id=None if document_type == "policy" else current_user.id,
            storage_fingerprint=storage_fingerprint,
        )
        if duplicate_result.get("duplicate") and duplicate_result.get("document") is not None:
            existing_document = duplicate_result["document"]
            log_event(
                "DUPLICATE_SKIP",
                user_id=current_user.id,
                document_id=str(existing_document.id),
                document_hash=duplicate_result.get("document_hash") or "",
                duplicate_reason=duplicate_result.get("reason") or "duplicate",
                filename=file.filename,
                stage="pre_storage",
            )
            log_event(
                "EMBEDDING_SKIPPED_DUPLICATE",
                user_id=current_user.id,
                document_id=str(existing_document.id),
                document_hash=duplicate_result.get("document_hash") or "",
                duplicate_reason=duplicate_result.get("reason") or "duplicate",
                filename=file.filename,
            )
            return api_payload(
                data={
                    "status": "already_uploaded",
                    "filename": file.filename,
                    "stored_filename": existing_document.filename,
                    "document_id": str(existing_document.id),
                    "processing_state": "ready" if int(existing_document.chunk_count or 0) > 0 else "processing",
                    "embedding_status": public_document_status(existing_document.embedding_status),
                    "chunk_count": int(existing_document.chunk_count or 0),
                    "file_size": int(existing_document.file_size or len(file_bytes)),
                    "document_mode": normalized_document_mode,
                    "document_type": existing_document.document_type,
                    "visibility": normalized_visibility,
                    "source_type": "company" if existing_document.document_type == "policy" else "personal",
                    "vector_collection": existing_document.vector_collection or "",
                    "source_link": existing_document.url or "",
                    "duplicate_reason": duplicate_result.get("reason") or "duplicate",
                }
            )
    except Exception:
        db.rollback()
        raise

    try:
        stored_document = store_uploaded_pdf(file.filename, file_bytes)
    except pypdf.errors.EmptyFileError:
        raise HTTPException(status_code=400, detail="Empty PDF file.")
    except pypdf.errors.PdfReadError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF: {str(exc)}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to store uploaded PDF.") from exc

    try:
        document_record, document_hash, storage_fingerprint, _scope_settings = register_uploaded_document(
            db=db,
            current_user=current_user,
            stored_document=stored_document,
            file_bytes=file_bytes,
            document_type=document_type,
            visibility=normalized_visibility,
            request_id=request_id,
            source="upload",
        )
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document_record)
        invalidate_response_caches()
        reused_existing_document = (
            str(document_record.filename or "").strip()
            != str(stored_document.get("stored_filename") or "").strip()
            and (
                str(getattr(document_record, "document_hash", "") or "").strip() == str(document_hash or "").strip()
                or str(getattr(document_record, "storage_fingerprint", "") or "").strip() == str(storage_fingerprint or "").strip()
            )
        )
    except Exception as exc:
        db.rollback()
        cleanup_failed_upload(stored_document)
        raise HTTPException(status_code=500, detail="Failed to save uploaded document metadata.") from exc

    if reused_existing_document:
        cleanup_failed_upload(stored_document)
        log_event(
            "DUPLICATE_SKIP",
            user_id=current_user.id,
            document_id=str(document_record.id),
            document_hash=document_hash,
            storage_fingerprint=storage_fingerprint,
            duplicate_filename=stored_document.get("stored_filename") or "",
            canonical_filename=document_record.filename,
            duplicate_reason="mysql_registry_reused_after_storage",
            stage="post_storage_pre_embedding",
        )
        log_event(
            "VECTOR_REUSED",
            user_id=current_user.id,
            document_id=str(document_record.id),
            document_hash=document_hash,
            storage_fingerprint=storage_fingerprint,
            reason="duplicate_document_registry_match",
        )
        return api_payload(
            data={
                "status": "already_uploaded",
                "filename": file.filename,
                "stored_filename": document_record.filename,
                "document_id": str(document_record.id),
                "processing_state": "ready" if int(document_record.chunk_count or 0) > 0 else "processing",
                "embedding_status": public_document_status(document_record.embedding_status),
                "chunk_count": int(document_record.chunk_count or 0),
                "file_size": int(document_record.file_size or len(file_bytes)),
                "document_mode": normalized_document_mode,
                "document_type": document_record.document_type,
                "visibility": normalized_visibility,
                "source_type": "company" if document_record.document_type == "policy" else "personal",
                "vector_collection": document_record.vector_collection or "",
                "source_link": document_record.url or "",
                "duplicate_reason": "mysql_registry_reused_after_storage",
            }
        )

    try:
        update_embedding_result(document_record.filename, embedding_status=DOCUMENT_STATUS_INDEXING, db=db)
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document_record)
        invalidate_response_caches()
    except Exception:
        db.rollback()

    try:
        register_document_context(
            document_record.id,
            filename=document_record.filename,
            original_filename=document_record.original_filename,
            document_scope=document_type,
            user_id=current_user.id if document_type != "policy" else None,
        )
    except Exception:
        pass

    log_event(
        "upload_success",
        user_id=current_user.id,
        role=user_role,
        portal_role=resolve_portal_role(current_user),
        document_mode=normalized_document_mode,
        document_type=document_type,
        visibility=normalized_visibility,
        filename=document_record.filename,
        document_id=document_record.id,
        request_id=request_id,
        document_hash=document_hash,
        storage_fingerprint=storage_fingerprint,
    )
    bump_vector_cache_version()
    invalidate_response_caches()
    schedule_document_embedding(
        document_record=document_record,
        stored_document=stored_document,
        current_user=current_user,
        file_bytes=file_bytes,
        request_id=request_id,
        source="upload",
    )

    return api_payload(
        data={
            "status": "uploaded",
            "filename": file.filename,
            "stored_filename": document_record.filename,
            "document_id": str(document_record.id),
            "processing_state": "processing",
            "embedding_status": public_document_status(document_record.embedding_status),
            "chunk_count": 0,
            "file_size": len(file_bytes),
            "document_mode": normalized_document_mode,
            "document_type": document_type,
            "visibility": normalized_visibility,
            "source_type": "company" if normalized_visibility == "company" else "personal",
            "vector_collection": document_record.vector_collection or "",
            "source_link": document_record.url or "",
            "scope": getattr(document_record, "scope", None) or ("company" if document_type == "policy" else "personal"),
            "bucket_type": getattr(document_record, "bucket_type", None) or ("company" if document_type == "policy" else "personal"),
        }
    )


@router.post("/summarize")
async def summarize(file: UploadFile = File(...), current_user: User = Depends(get_current_user)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if not file_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format.")

    summaries_dir = Path("temp_summaries")
    summaries_dir.mkdir(parents=True, exist_ok=True)
    temp_path = summaries_dir / file.filename
    with open(temp_path, "wb") as target:
        target.write(file_bytes)

    try:
        documents = PyPDFLoader(str(temp_path)).load()
    except pypdf.errors.EmptyFileError:
        raise HTTPException(status_code=400, detail="Empty PDF file.")
    except pypdf.errors.PdfReadError:
        raise HTTPException(status_code=400, detail="Invalid PDF format.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to parse document for summarization.") from exc

    if not documents:
        raise HTTPException(status_code=400, detail="Uploaded PDF has no readable text.")
    full_text = "\n".join(document.page_content for document in documents)
    if not full_text.strip():
        raise HTTPException(status_code=400, detail="Uploaded PDF has no readable text.")

    llm = get_llm()
    summary_prompt = (
        "Summarize the uploaded document in a clear concise way. "
        "Cover the main purpose, key points, and important details.\n\n"
        f"Document:\n{full_text[:12000]}"
    )
    response = llm.invoke(summary_prompt)
    return api_payload(
        data={
            "filename": file.filename,
            "summary": response.content if hasattr(response, "content") else str(response),
        }
    )
