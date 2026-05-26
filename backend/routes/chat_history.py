from fastapi import APIRouter, Depends
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.core import log_event, normalize_conversation_id
from backend.core.document_lifecycle import delete_unreferenced_personal_documents_for_user
from backend.db import get_db
from backend.models import ChatHistory, User

from .auth import get_current_user, resolve_portal_role
from .common import (
    HR_REQUEST_PREFIX,
    ChatDeletePayload,
    ChatRenamePayload,
    action_error,
    action_payload,
    api_payload,
    normalize_title,
)
from .query_cache import cached_poll_response, invalidate_response_caches

router = APIRouter(tags=["chat"])


@router.get("/chat-history")
def chat_history(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user_role = resolve_portal_role(current_user)

    def build_history_payload():
        query = db.query(ChatHistory)
        query = query.filter(
            or_(
                ChatHistory.conversation_id.is_(None),
                ~ChatHistory.conversation_id.like(f"{HR_REQUEST_PREFIX}%"),
            )
        )
        if user_role != "admin":
            query = query.filter(ChatHistory.user_id == current_user.id)
        history = query.order_by(ChatHistory.created_at.asc(), ChatHistory.id.asc()).all()
        return api_payload(
            data={
                "history": [
                    {
                        "id": item.id,
                        "conversation_id": normalize_conversation_id(item.conversation_id) or f"legacy:{item.id}",
                        "conversation_title": item.conversation_title or item.question,
                        "question": item.question,
                        "answer": item.answer,
                        "document_name": item.document_name,
                        "page_number": item.page_number,
                        "created_at": item.created_at.isoformat() if item.created_at else None,
                        "highlighted_pdf_path": None,
                        "highlight_boxes": [],
                    }
                    for item in history
                ]
            }
        )

    return cached_poll_response(endpoint="/chat-history", user_id=current_user.id, user_role=user_role, builder=build_history_payload)


@router.post("/chat-history/rename")
def rename_chat_history(data: ChatRenamePayload, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conversation_id = normalize_conversation_id(data.conversation_id)
    title = normalize_title(data.title)
    if not conversation_id:
        return action_error(400, "Conversation ID is required.")
    if conversation_id.startswith(HR_REQUEST_PREFIX):
        return action_error(404, "Conversation not found.")
    if not title:
        return action_error(400, "Conversation title is required.")

    query = db.query(ChatHistory).filter(ChatHistory.conversation_id == conversation_id)
    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)
    updated_rows = query.update({"conversation_title": title}, synchronize_session=False)
    if not updated_rows:
        return action_error(404, "Conversation not found.")

    db.commit()
    invalidate_response_caches()
    log_event("chat_history_renamed", user_id=current_user.id, conversation_id=conversation_id, updated_rows=updated_rows)
    return action_payload(True, "Conversation renamed successfully.", conversation_id=conversation_id, title=title)


@router.post("/chat-history/delete")
def delete_chat_history(data: ChatDeletePayload, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conversation_id = normalize_conversation_id(data.conversation_id)
    if not conversation_id:
        return action_error(400, "Conversation ID is required.")
    if conversation_id.startswith(HR_REQUEST_PREFIX):
        return action_error(404, "Conversation not found.")

    query = db.query(ChatHistory).filter(ChatHistory.conversation_id == conversation_id)
    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)
    rows_to_delete = query.all()
    personal_cleanup_document_ids = [
        str(item.document_id or "").strip()
        for item in rows_to_delete
        if str(item.scope or "").strip().lower() == "personal" and str(item.document_id or "").strip()
    ]
    deleted_rows = query.delete(synchronize_session=False)
    if not deleted_rows:
        return action_error(404, "Conversation not found.")

    db.commit()
    invalidate_response_caches()
    cleanup_result = delete_unreferenced_personal_documents_for_user(
        current_user.id,
        personal_cleanup_document_ids,
    )
    log_event("chat_history_deleted", user_id=current_user.id, conversation_id=conversation_id, deleted_rows=deleted_rows)
    return action_payload(
        True,
        "Conversation deleted successfully.",
        conversation_id=conversation_id,
        deleted_rows=deleted_rows,
        personal_document_cleanup=cleanup_result,
    )
