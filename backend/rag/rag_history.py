import re
import time
import json

from sqlalchemy.orm import Session

from backend.models import ChatHistory

from .normalization import normalize_conversation_id


def default_conversation_title(question: str) -> str:
    normalized = re.sub(r"\s+", " ", (question or "").strip())
    if not normalized:
        return "New chat"
    return normalized[:255]


def resolve_conversation_title(title: str, question: str) -> str:
    normalized = re.sub(r"\s+", " ", (title or "").strip())
    return normalized[:255] if normalized else default_conversation_title(question)


def save_chat_history(
    db: Session,
    user_id: int,
    question: str,
    answer: str,
    details,
    *,
    conversation_id: str = "",
    conversation_title: str = "",
):
    citation_payload = {
        "document_id": details.get("document_id"),
        "source_name": details.get("source_name") or details.get("document_name"),
        "page_number": details.get("page_number"),
        "signed_url": details.get("signed_url") or details.get("source_link"),
        "preview_url": details.get("preview_url") or details.get("highlighted_pdf_path"),
        "mime_type": details.get("mime_type") or "application/pdf",
        "bucket_source": details.get("bucket_source") or "",
        "scope": details.get("scope") or "",
        "file_url": details.get("file_url") or "",
    }
    chat = ChatHistory(
        user_id=user_id,
        conversation_id=normalize_conversation_id(conversation_id) or f"legacy:{int(time.time() * 1000)}:{user_id}",
        conversation_title=resolve_conversation_title(conversation_title, question),
        question=question,
        answer=answer,
        document_name=details["document_name"],
        document_id=details.get("document_id"),
        page_number=details["page_number"],
        scope=str(details.get("scope") or "company"),
        source_link=details.get("source_link") or details.get("signed_url") or "",
        citation_payload=json.dumps(citation_payload),
        retrieval_payload=json.dumps(
            {
                "document_id": details.get("document_id"),
                "scope": details.get("scope"),
                "bucket_source": details.get("bucket_source"),
            }
        ),
    )
    db.add(chat)
    db.commit()
