import enum

from sqlalchemy import Column, DateTime, Enum, ForeignKey, Integer, String, Text
from sqlalchemy.sql import func

from backend.db import Base
from backend.services.document_status import DOCUMENT_STATUS_INDEXING


class Role(str, enum.Enum):
    employee = "employee"
    management = "management"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(String, unique=True)
    name = Column(String)
    username = Column(String, unique=True)
    email = Column(String, unique=True)
    phone = Column(String)
    password = Column(String)
    role = Column(Enum(Role))
    tenant_id = Column(String, default="default", nullable=False, index=True)
    portal_role = Column(String(50), nullable=False, default="employee")


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    conversation_id = Column(String(120), nullable=True, index=True)
    conversation_title = Column(String(255), nullable=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    document_name = Column(String(255))
    document_id = Column(String(120), nullable=True, index=True)
    page_number = Column(Integer)
    scope = Column(String(50), nullable=False, default="company", index=True)
    source_link = Column(Text, nullable=True)
    citation_payload = Column(Text, nullable=True)
    retrieval_payload = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    tenant_id = Column(String, default="default", nullable=False, index=True)


class Document(Base):
    __tablename__ = "policy_documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), unique=True, nullable=False, index=True)
    original_filename = Column(String(255), nullable=False, index=True)
    url = Column("supabase_url", Text)
    storage_backend = Column(String(50), nullable=False, default="supabase")
    storage_path = Column(String(1024), nullable=True)
    local_source_path = Column(String(1024))
    uploaded_by = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    owner_user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    document_type = Column(String(50), nullable=False, default="policy", index=True)
    scope = Column(String(50), nullable=False, default="company", index=True)
    bucket_type = Column(String(50), nullable=False, default="company", index=True)
    upload_status = Column(String(50), nullable=False, default="uploaded", index=True)
    file_size = Column(Integer, nullable=False, default=0)
    mime_type = Column(String(255), nullable=False, default="application/pdf")
    embedding_status = Column(String(50), nullable=False, default=DOCUMENT_STATUS_INDEXING, index=True)
    chunk_count = Column(Integer, nullable=False, default=0)
    embedding_model = Column(String(255))
    embedding_version = Column(String(128))
    vector_collection = Column(String(255))
    upload_date = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_processed = Column(DateTime(timezone=True))
    tenant_id = Column(String, default="default", nullable=False, index=True)
    document_hash = Column(String(64), nullable=True, index=True)
    storage_fingerprint = Column(String(128), nullable=True)
    metadata_version = Column(String(32), nullable=False, default="v9")


class HrRequest(Base):
    __tablename__ = "hr_requests"

    id = Column(Integer, primary_key=True, index=True)
    public_id = Column(String(120), unique=True, nullable=False, index=True)
    requester_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    requester_key = Column(String(255), nullable=False, default="")
    requester_name = Column(String(255), nullable=False, default="")
    requester_email = Column(String(255), nullable=True)
    subject = Column(String(500), nullable=False)
    description = Column(Text, nullable=True)
    priority = Column(String(50), nullable=False, default="medium")
    status = Column(String(50), nullable=False, default="open", index=True)
    metadata_payload = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    tenant_id = Column(String, default="default", nullable=False, index=True)


class HrReply(Base):
    __tablename__ = "hr_replies"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(Integer, ForeignKey("hr_requests.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    user_name = Column(String(255), nullable=False, default="")
    user_role = Column(String(50), nullable=False, default="hr")
    event_type = Column(String(32), nullable=False, default="reply")
    status_value = Column(String(50), nullable=True)
    message = Column(Text, nullable=False)
    metadata_payload = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
