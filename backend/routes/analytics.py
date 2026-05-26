from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.core import normalize_role
from backend.db import get_db
from backend.models import ChatHistory, Document, User

from .auth import get_current_user, resolve_portal_role
from .common import HR_REQUEST_PREFIX, api_payload

router = APIRouter(tags=["analytics"])


def _non_hr_history_query(db: Session):
    return db.query(ChatHistory).filter(
        or_(
            ChatHistory.conversation_id.is_(None),
            ~ChatHistory.conversation_id.like(f"{HR_REQUEST_PREFIX}%"),
        )
    )


@router.get("/analytics/admin")
def admin_analytics(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if resolve_portal_role(current_user) != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    chat_history_query = _non_hr_history_query(db)
    return api_payload(
        data={
            "total_users": db.query(User).count(),
            "total_documents": db.query(Document).count(),
            "total_queries": chat_history_query.count(),
        }
    )


@router.get("/analytics/hr")
def hr_analytics(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if resolve_portal_role(current_user) not in {"admin", "hr"}:
        raise HTTPException(status_code=403, detail="HR access required.")

    history_query = _non_hr_history_query(db)
    active_employee_ids = {user_id for (user_id,) in history_query.with_entities(ChatHistory.user_id).distinct().all()}
    document_usage_rows = history_query.with_entities(ChatHistory.document_name).filter(ChatHistory.document_name.isnot(None)).all()
    document_usage = {}
    for (document_name,) in document_usage_rows:
        if document_name:
            document_usage[document_name] = document_usage.get(document_name, 0) + 1

    return api_payload(
        data={
            "active_employees": len(active_employee_ids),
            "query_frequency": history_query.count(),
            "document_usage": [
                {"filename": name, "count": count}
                for name, count in sorted(document_usage.items(), key=lambda item: item[1], reverse=True)[:10]
            ],
        }
    )
