import json
import logging
import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.db import get_db
from backend.models import HrReply, HrRequest, User

from .auth import get_current_user, resolve_portal_role
from .common import (
    HR_REQUEST_PREFIX,
    action_error,
    api_payload,
    normalize_hr_request_id,
    normalize_title,
)

router = APIRouter(tags=["hr"])
logger = logging.getLogger(__name__)

REQUEST_STATUSES = {"open", "in_progress", "closed"}
REQUEST_PRIORITIES = {"low", "medium", "high"}
STAFF_ROLES = {"admin", "hr"}


class CreateRequestBody(BaseModel):
    subject: str
    description: str = ""
    priority: str = "medium"


class ReplyBody(BaseModel):
    request_id: str
    message: str


class UpdateStatusBody(BaseModel):
    request_id: str
    status: str


def _normalize_text(value: str, *, limit: int | None = None) -> str:
    normalized = str(value or "").strip()
    if limit is not None:
        return normalized[:limit]
    return normalized


def _normalize_priority(value: str) -> str:
    normalized = _normalize_text(value).lower()
    return normalized if normalized in REQUEST_PRIORITIES else "medium"


def _normalize_status(value: str, fallback: str = "open") -> str:
    normalized = _normalize_text(value).lower()
    return normalized if normalized in REQUEST_STATUSES else fallback


def _user_key(user: User | None, fallback=None) -> str:
    if user is None:
        return str(fallback or "").strip()

    return (
        str(user.employee_id or "").strip()
        or str(user.username or "").strip()
        or str(fallback or user.id or "").strip()
    )


def _user_name(user: User | None, fallback: str = "User") -> str:
    if user is None:
        return fallback
    return _normalize_text(user.name or user.username or fallback, limit=255) or fallback


def _isoformat(value) -> str:
    return value.isoformat() if value else ""


def _request_metadata(request_row: HrRequest) -> dict[str, object]:
    try:
        payload = json.loads(str(getattr(request_row, "metadata_payload", None) or "").strip() or "{}")
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _reply_metadata(reply_row: HrReply) -> dict[str, object]:
    try:
        payload = json.loads(str(getattr(reply_row, "metadata_payload", None) or "").strip() or "{}")
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _serialize_reply(reply_row: HrReply):
    reply_payload = _reply_metadata(reply_row)
    event_type = _normalize_text(reply_row.event_type or reply_payload.get("type") or "reply", limit=32).lower() or "reply"
    message = _normalize_text(reply_row.message or reply_payload.get("message") or "", limit=4000)
    if event_type == "status":
        status_value = _normalize_status(reply_row.status_value or reply_payload.get("status"), "open")
        message = message or f"Status updated to {status_value.replace('_', ' ')}."

    return {
        "id": reply_row.id,
        "requestId": normalize_hr_request_id(getattr(reply_row, "request_public_id", "") or ""),
        "userId": _normalize_text(reply_payload.get("user_id") or reply_row.user_id, limit=255),
        "userRecordId": reply_row.user_id,
        "userName": _normalize_text(reply_row.user_name or reply_payload.get("user_name") or "User", limit=255),
        "userRole": _normalize_text(reply_row.user_role or reply_payload.get("user_role") or "employee", limit=50) or "employee",
        "message": message,
        "createdAt": _isoformat(reply_row.created_at),
        "eventType": event_type,
    }


def _serialize_request(request_row: HrRequest, replies=None):
    request_payload = _request_metadata(request_row)
    normalized_public_id = normalize_hr_request_id(
        getattr(request_row, "public_id", None) or f"{HR_REQUEST_PREFIX}{request_row.id}"
    )
    serialized_replies = []
    latest_updated_at = getattr(request_row, "updated_at", None) or getattr(request_row, "created_at", None)

    for reply in replies or []:
        reply.request_public_id = normalized_public_id
        serialized_reply = _serialize_reply(reply)
        serialized_replies.append(serialized_reply)
        if getattr(reply, "created_at", None) is not None:
            latest_updated_at = reply.created_at

    return {
        "id": normalized_public_id,
        "requesterId": _normalize_text(
            getattr(request_row, "requester_key", None)
            or request_payload.get("requester_id")
            or request_row.requester_id,
            limit=255,
        ),
        "requesterUserId": request_row.requester_id,
        "requesterName": _normalize_text(
            request_row.requester_name
            or request_payload.get("requester_name")
            or "Employee",
            limit=255,
        ),
        "requesterEmail": _normalize_text(
            request_row.requester_email or request_payload.get("requester_email") or "",
            limit=255,
        ),
        "subject": normalize_title(request_row.subject or request_payload.get("subject") or "HR Request"),
        "description": _normalize_text(request_row.description or request_payload.get("description") or "", limit=4000),
        "priority": _normalize_priority(request_row.priority or request_payload.get("priority") or "medium"),
        "status": _normalize_status(request_row.status or request_payload.get("status") or "open"),
        "createdAt": _isoformat(request_row.created_at),
        "updatedAt": _isoformat(latest_updated_at),
        "replies": serialized_replies,
    }


def _request_by_public_id(db: Session, request_id: str):
    normalized_public_id = normalize_hr_request_id(request_id)
    if not normalized_public_id:
        return None

    return (
        db.query(HrRequest)
        .filter(HrRequest.public_id == normalized_public_id)
        .first()
    )


def _request_replies(db: Session, request_row: HrRequest):
    return (
        db.query(HrReply)
        .filter(HrReply.request_id == request_row.id)
        .order_by(HrReply.created_at.asc(), HrReply.id.asc())
        .all()
    )


def _can_access_request(current_user: User, request_row: HrRequest) -> bool:
    if request_row is None:
        return False
    if resolve_portal_role(current_user) in STAFF_ROLES:
        return True
    return int(request_row.requester_id or 0) == int(current_user.id or 0)


@router.post("/hr/requests")
def create_request(
    body: CreateRequestBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    subject = normalize_title(body.subject)
    description = _normalize_text(body.description, limit=4000)
    priority = _normalize_priority(body.priority)

    if not subject:
        return action_error(400, "Subject is required.")

    public_id = f"{HR_REQUEST_PREFIX}{uuid.uuid4().hex[:16]}"
    metadata_payload = {
        "kind": "docktalk_hr_request",
        "type": "request",
        "subject": subject,
        "description": description,
        "priority": priority,
        "status": "open",
        "requester_id": _user_key(current_user, fallback=current_user.id),
        "requester_name": _user_name(current_user, "Employee"),
        "requester_email": _normalize_text(current_user.email, limit=255),
    }
    request_row = HrRequest(
        public_id=public_id,
        requester_id=current_user.id,
        requester_key=_user_key(current_user, fallback=current_user.id),
        requester_name=_user_name(current_user, "Employee"),
        requester_email=_normalize_text(current_user.email, limit=255) or None,
        subject=subject,
        description=description,
        priority=priority,
        status="open",
        metadata_payload=json.dumps(metadata_payload),
        tenant_id=getattr(current_user, "tenant_id", "default") or "default",
    )

    try:
        db.add(request_row)
        db.commit()
        db.refresh(request_row)
    except Exception:
        db.rollback()
        logger.exception("HR request creation failed for user_id=%s", current_user.id)
        return action_error(503, "Unable to save the HR request right now.")

    logger.info("HR request created | request_id=%s user_id=%s", public_id, current_user.id)
    return api_payload(data={"request": _serialize_request(request_row, [])})


@router.get("/hr/requests")
def list_requests(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        current_role = resolve_portal_role(current_user)
        query = db.query(HrRequest)
        if current_role not in STAFF_ROLES:
            query = query.filter(HrRequest.requester_id == current_user.id)
        request_rows = query.order_by(HrRequest.updated_at.desc(), HrRequest.id.desc()).all()
    except Exception:
        logger.exception("HR request listing failed for user_id=%s", current_user.id)
        return action_error(503, "Unable to load HR requests right now.")

    requests = []
    for request_row in request_rows:
        replies = _request_replies(db, request_row)
        requests.append(_serialize_request(request_row, replies))

    requests.sort(
        key=lambda item: item.get("updatedAt") or item.get("createdAt") or "",
        reverse=True,
    )
    return api_payload(data={"requests": requests})


@router.post("/hr/reply")
def reply_to_request(
    body: ReplyBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    message = _normalize_text(body.message, limit=4000)
    request_row = _request_by_public_id(db, body.request_id)

    if not request_row:
        return action_error(404, "Request not found.")
    if not _can_access_request(current_user, request_row):
        return action_error(403, "You do not have access to this request.")
    if not message:
        return action_error(400, "Reply message is required.")

    payload = {
        "kind": "docktalk_hr_request",
        "type": "reply",
        "message": message,
        "user_name": _user_name(current_user),
        "user_role": resolve_portal_role(current_user),
        "user_id": _user_key(current_user, fallback=current_user.id),
    }
    reply_row = HrReply(
        request_id=request_row.id,
        user_id=current_user.id,
        user_name=_user_name(current_user),
        user_role=resolve_portal_role(current_user),
        event_type="reply",
        status_value=None,
        message=message,
        metadata_payload=json.dumps(payload),
    )

    try:
        db.add(reply_row)
        request_row.updated_at = getattr(reply_row, "created_at", None) or request_row.updated_at
        db.commit()
        db.refresh(reply_row)
    except Exception:
        db.rollback()
        logger.exception(
            "HR reply creation failed | request_id=%s user_id=%s",
            request_row.public_id,
            current_user.id,
        )
        return action_error(503, "Unable to save the reply right now.")

    reply_row.request_public_id = request_row.public_id
    logger.info("HR reply saved | request_id=%s user_id=%s", request_row.public_id, current_user.id)
    return api_payload(data={"reply": _serialize_reply(reply_row)})


@router.post("/hr/requests/status")
def update_request_status(
    body: UpdateStatusBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    current_role = resolve_portal_role(current_user)
    if current_role not in STAFF_ROLES:
        return action_error(403, "Only HR and admins can update request status.")

    request_row = _request_by_public_id(db, body.request_id)
    if not request_row:
        return action_error(404, "Request not found.")

    next_status = _normalize_status(body.status)
    request_row.status = next_status
    payload = {
        "kind": "docktalk_hr_request",
        "type": "status",
        "status": next_status,
        "message": f"Status updated to {next_status.replace('_', ' ')}.",
        "user_name": _user_name(current_user),
        "user_role": current_role,
        "user_id": _user_key(current_user, fallback=current_user.id),
    }
    reply_row = HrReply(
        request_id=request_row.id,
        user_id=current_user.id,
        user_name=_user_name(current_user),
        user_role=current_role,
        event_type="status",
        status_value=next_status,
        message=payload["message"],
        metadata_payload=json.dumps(payload),
    )

    try:
        db.add(reply_row)
        db.commit()
        db.refresh(request_row)
    except Exception:
        db.rollback()
        logger.exception(
            "HR request status update failed | request_id=%s user_id=%s",
            request_row.public_id,
            current_user.id,
        )
        return action_error(503, "Unable to update the request status right now.")

    replies = _request_replies(db, request_row)
    logger.info(
        "HR request status updated | request_id=%s status=%s user_id=%s",
        request_row.public_id,
        next_status,
        current_user.id,
    )
    return api_payload(data={"request": _serialize_request(request_row, replies)})
