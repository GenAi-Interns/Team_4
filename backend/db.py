import json
import logging
import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker

from backend.services.document_status import DOCUMENT_STATUS_INDEXING

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)

    try:
        return int(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _normalize_database_url(url: str) -> str:
    normalized = str(url or "").strip()

    if normalized.startswith("mysql://"):
        return normalized.replace("mysql://", "mysql+pymysql://", 1)

    return normalized


def _build_database_url() -> str:
    configured_url = _normalize_database_url(
        os.getenv("DATABASE_URL") or os.getenv("MYSQL_DATABASE_URL") or ""
    )

    if configured_url:
        return configured_url

    host = (os.getenv("DB_HOST") or "127.0.0.1").strip()
    port = (os.getenv("DB_PORT") or "3307").strip()
    name = (os.getenv("DB_NAME") or "policy_ai").strip()
    user = (os.getenv("DB_USER") or "root").strip()
    password = os.getenv("DB_PASSWORD")

    if password is None:
        raise RuntimeError(
            "Database configuration missing. Set DATABASE_URL or DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD."
        )

    return (
        f"mysql+pymysql://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{name}"
    )


def _build_connect_args() -> dict:
    connect_args = {
        "connect_timeout": _env_int("DB_CONNECT_TIMEOUT", 10),
        "charset": (os.getenv("DB_CHARSET") or "utf8mb4").strip(),
    }

    read_timeout = _env_int("DB_READ_TIMEOUT", 30)
    write_timeout = _env_int("DB_WRITE_TIMEOUT", 30)

    if read_timeout > 0:
        connect_args["read_timeout"] = read_timeout

    if write_timeout > 0:
        connect_args["write_timeout"] = write_timeout

    if _env_bool("DB_SSL_DISABLED", False):
        return connect_args

    ssl_mode = (os.getenv("DB_SSL_MODE") or "").strip().lower()
    ssl_options = {}

    for env_name, ssl_key in (
        ("DB_SSL_CA", "ca"),
        ("DB_SSL_CERT", "cert"),
        ("DB_SSL_KEY", "key"),
    ):
        value = (os.getenv(env_name) or "").strip()

        if value:
            ssl_options[ssl_key] = value

    if ssl_mode in {"require", "required", "verify_ca", "verify_identity"} or ssl_options:
        connect_args["ssl"] = ssl_options

    return connect_args


DATABASE_URL = _build_database_url()

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=_env_int("DB_POOL_RECYCLE", 1800),
    pool_size=_env_int("DB_POOL_SIZE", 5),
    max_overflow=_env_int("DB_MAX_OVERFLOW", 10),
    pool_timeout=_env_int("DB_POOL_TIMEOUT", 30),
    pool_use_lifo=_env_bool("DB_POOL_USE_LIFO", True),
    connect_args=_build_connect_args(),
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def pool_diagnostics() -> dict[str, int | str]:
    pool = engine.pool

    def read_metric(name: str):
        metric = getattr(pool, name, None)
        if metric is None:
            return "unsupported"
        try:
            return int(metric() if callable(metric) else metric)
        except Exception:
            return "unsupported"

    return {
        "checkedout": read_metric("checkedout"),
        "overflow": read_metric("overflow"),
        "size": read_metric("size"),
    }


def _column_names(connection, table_name: str) -> set[str]:
    return {column["name"] for column in inspect(connection).get_columns(table_name)}


def _index_exists(connection, *, table_name: str, index_name: str) -> bool:
    try:
        row = connection.execute(
            text(
                "SELECT 1 "
                "FROM information_schema.statistics "
                "WHERE table_schema = DATABASE() "
                "AND table_name = :table_name "
                "AND index_name = :index_name "
                "LIMIT 1"
            ),
            {"table_name": table_name, "index_name": index_name},
        ).first()
        return row is not None
    except Exception:
        try:
            indexes = inspect(connection).get_indexes(table_name)
            return any(str(index.get("name") or "") == index_name for index in indexes)
        except Exception:
            return False


def _ensure_index(connection, *, table_name: str, index_name: str, ddl: str) -> None:
    if _index_exists(connection, table_name=table_name, index_name=index_name):
        return
    connection.execute(text(ddl))


def _safe_json_dict(raw_value) -> dict[str, object]:
    try:
        payload = json.loads(str(raw_value or "").strip() or "{}")
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _normalize_hr_status(value: str, fallback: str = "open") -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in {"open", "in_progress", "closed"} else fallback


def _normalize_hr_priority(value: str, fallback: str = "medium") -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in {"low", "medium", "high"} else fallback


def _backfill_legacy_hr_workflows() -> None:
    from backend.models import ChatHistory, HrReply, HrRequest

    with SessionLocal() as session:
        try:
            existing_public_ids = {
                str(public_id).strip()
                for (public_id,) in session.query(HrRequest.public_id).all()
                if str(public_id or "").strip()
            }

            legacy_rows = (
                session.query(ChatHistory)
                .filter(ChatHistory.conversation_id.like("hrreq:%"))
                .order_by(ChatHistory.created_at.asc(), ChatHistory.id.asc())
                .all()
            )
            if not legacy_rows:
                return

            grouped_rows: dict[str, list[ChatHistory]] = {}
            for row in legacy_rows:
                conversation_id = str(row.conversation_id or "").strip()
                if not conversation_id:
                    continue
                grouped_rows.setdefault(conversation_id, []).append(row)

            for public_id, rows in grouped_rows.items():
                if public_id in existing_public_ids or not rows:
                    continue

                root_row = rows[0]
                root_payload = _safe_json_dict(root_row.answer)
                request_row = HrRequest(
                    public_id=public_id,
                    requester_id=int(root_row.user_id or 0),
                    requester_key=str(
                        root_payload.get("requester_id") or root_row.user_id or ""
                    )[:255],
                    requester_name=str(
                        root_payload.get("requester_name")
                        or root_row.conversation_title
                        or "Employee"
                    )[:255],
                    requester_email=str(root_payload.get("requester_email") or "")[:255] or None,
                    subject=str(
                        root_payload.get("subject")
                        or root_row.conversation_title
                        or "HR Request"
                    )[:500],
                    description=str(
                        root_payload.get("description")
                        or root_row.question
                        or ""
                    ),
                    priority=_normalize_hr_priority(root_payload.get("priority") or "medium"),
                    status=_normalize_hr_status(root_payload.get("status") or "open"),
                    metadata_payload=json.dumps(root_payload) if root_payload else None,
                    tenant_id=str(root_row.tenant_id or "default") or "default",
                )
                if getattr(root_row, "created_at", None) is not None:
                    request_row.created_at = root_row.created_at
                    request_row.updated_at = root_row.created_at
                session.add(request_row)
                session.flush()

                latest_updated_at = getattr(request_row, "updated_at", None)
                for reply_row in rows[1:]:
                    reply_payload = _safe_json_dict(reply_row.answer)
                    event_type = str(reply_payload.get("type") or "reply").strip().lower() or "reply"
                    status_value = None
                    if event_type == "status" or reply_payload.get("status"):
                        status_value = _normalize_hr_status(
                            str(reply_payload.get("status") or request_row.status)
                        )
                        request_row.status = status_value
                    reply_model = HrReply(
                        request_id=int(request_row.id),
                        user_id=int(reply_row.user_id or 0),
                        user_name=str(reply_payload.get("user_name") or "")[:255] or "User",
                        user_role=str(reply_payload.get("user_role") or "employee")[:50] or "employee",
                        event_type=event_type[:32],
                        status_value=status_value,
                        message=str(
                            reply_payload.get("message")
                            or reply_row.question
                            or reply_row.conversation_title
                            or ""
                        ),
                        metadata_payload=json.dumps(reply_payload) if reply_payload else None,
                    )
                    if getattr(reply_row, "created_at", None) is not None:
                        reply_model.created_at = reply_row.created_at
                        latest_updated_at = reply_row.created_at
                    session.add(reply_model)

                if latest_updated_at is not None:
                    request_row.updated_at = latest_updated_at
                existing_public_ids.add(public_id)

            session.commit()
        except Exception:
            session.rollback()
            raise


def ensure_policy_documents_schema():
    from backend.models import HrReply, HrRequest

    inspector = inspect(engine)

    if inspector.has_table("users"):
        with engine.begin() as connection:
            user_columns = _column_names(connection, "users")

            if "portal_role" not in user_columns:
                connection.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN portal_role VARCHAR(50) NOT NULL DEFAULT 'employee'"
                    )
                )

            if "tenant_id" not in user_columns:
                connection.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"
                    )
                )

            refreshed_user_columns = _column_names(connection, "users")
            if "portal_role" in refreshed_user_columns and "role" in refreshed_user_columns:
                connection.execute(
                    text(
                        "UPDATE users "
                        "SET portal_role = CASE "
                        "WHEN portal_role IS NULL OR portal_role = '' THEN LOWER(CAST(role AS CHAR)) "
                        "WHEN LOWER(CAST(role AS CHAR)) = 'management' AND LOWER(portal_role) = 'employee' THEN 'management' "
                        "WHEN LOWER(portal_role) NOT IN ('employee', 'admin', 'management', 'hr') THEN LOWER(CAST(role AS CHAR)) "
                        "ELSE portal_role END"
                    )
                )

            _ensure_index(
                connection,
                table_name="users",
                index_name="ix_users_tenant_id",
                ddl="CREATE INDEX ix_users_tenant_id ON users (tenant_id)",
            )

    if inspector.has_table("chat_history"):
        with engine.begin() as connection:
            chat_columns = _column_names(connection, "chat_history")

            for column_name, ddl in (
                ("conversation_id", "ALTER TABLE chat_history ADD COLUMN conversation_id VARCHAR(120) NULL"),
                ("conversation_title", "ALTER TABLE chat_history ADD COLUMN conversation_title VARCHAR(255) NULL"),
                ("tenant_id", "ALTER TABLE chat_history ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"),
                ("document_id", "ALTER TABLE chat_history ADD COLUMN document_id VARCHAR(120) NULL"),
                ("scope", "ALTER TABLE chat_history ADD COLUMN scope VARCHAR(50) NOT NULL DEFAULT 'company'"),
                ("source_link", "ALTER TABLE chat_history ADD COLUMN source_link TEXT NULL"),
                ("citation_payload", "ALTER TABLE chat_history ADD COLUMN citation_payload TEXT NULL"),
                ("retrieval_payload", "ALTER TABLE chat_history ADD COLUMN retrieval_payload TEXT NULL"),
            ):
                if column_name not in chat_columns:
                    connection.execute(text(ddl))

            refreshed_chat_columns = _column_names(connection, "chat_history")
            if "conversation_id" in refreshed_chat_columns:
                connection.execute(
                    text(
                        "UPDATE chat_history "
                        "SET conversation_id = CONCAT('legacy:', CAST(id AS CHAR)) "
                        "WHERE conversation_id IS NULL OR conversation_id = ''"
                    )
                )
            if "conversation_title" in refreshed_chat_columns:
                connection.execute(
                    text(
                        "UPDATE chat_history "
                        "SET conversation_title = LEFT(question, 255) "
                        "WHERE conversation_title IS NULL OR conversation_title = ''"
                    )
                )
            if "scope" in refreshed_chat_columns:
                connection.execute(
                    text(
                        "UPDATE chat_history "
                        "SET scope = CASE "
                        "WHEN scope IS NULL OR scope = '' THEN 'company' "
                        "ELSE LOWER(scope) END"
                    )
                )

            for index_name, ddl in (
                ("ix_chat_history_conversation_id", "CREATE INDEX ix_chat_history_conversation_id ON chat_history (conversation_id)"),
                ("ix_chat_history_tenant_id", "CREATE INDEX ix_chat_history_tenant_id ON chat_history (tenant_id)"),
                ("ix_chat_history_document_id", "CREATE INDEX ix_chat_history_document_id ON chat_history (document_id)"),
                ("ix_chat_history_scope", "CREATE INDEX ix_chat_history_scope ON chat_history (scope)"),
            ):
                _ensure_index(connection, table_name="chat_history", index_name=index_name, ddl=ddl)

    if inspector.has_table("policy_documents"):
        with engine.begin() as connection:
            current_columns = _column_names(connection, "policy_documents")

            for column_name, ddl in (
                ("original_filename", "ALTER TABLE policy_documents ADD COLUMN original_filename VARCHAR(255) NULL"),
                ("supabase_url", "ALTER TABLE policy_documents ADD COLUMN supabase_url TEXT NULL"),
                ("storage_backend", "ALTER TABLE policy_documents ADD COLUMN storage_backend VARCHAR(50) NOT NULL DEFAULT 'supabase'"),
                ("storage_path", "ALTER TABLE policy_documents ADD COLUMN storage_path VARCHAR(1024) NULL"),
                ("tenant_id", "ALTER TABLE policy_documents ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"),
                ("local_source_path", "ALTER TABLE policy_documents ADD COLUMN local_source_path VARCHAR(1024) NULL"),
                ("uploaded_by", "ALTER TABLE policy_documents ADD COLUMN uploaded_by INTEGER NULL"),
                ("owner_user_id", "ALTER TABLE policy_documents ADD COLUMN owner_user_id INTEGER NULL"),
                ("document_type", "ALTER TABLE policy_documents ADD COLUMN document_type VARCHAR(50) NOT NULL DEFAULT 'policy'"),
                ("scope", "ALTER TABLE policy_documents ADD COLUMN scope VARCHAR(50) NOT NULL DEFAULT 'company'"),
                ("bucket_type", "ALTER TABLE policy_documents ADD COLUMN bucket_type VARCHAR(50) NOT NULL DEFAULT 'company'"),
                ("upload_status", "ALTER TABLE policy_documents ADD COLUMN upload_status VARCHAR(50) NOT NULL DEFAULT 'uploaded'"),
                ("file_size", "ALTER TABLE policy_documents ADD COLUMN file_size INTEGER NOT NULL DEFAULT 0"),
                ("mime_type", "ALTER TABLE policy_documents ADD COLUMN mime_type VARCHAR(255) NOT NULL DEFAULT 'application/pdf'"),
                ("chunk_count", "ALTER TABLE policy_documents ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0"),
                ("embedding_model", "ALTER TABLE policy_documents ADD COLUMN embedding_model VARCHAR(255) NULL"),
                ("embedding_version", "ALTER TABLE policy_documents ADD COLUMN embedding_version VARCHAR(128) NULL"),
                ("vector_collection", "ALTER TABLE policy_documents ADD COLUMN vector_collection VARCHAR(255) NULL"),
                ("last_processed", "ALTER TABLE policy_documents ADD COLUMN last_processed DATETIME NULL"),
                ("document_hash", "ALTER TABLE policy_documents ADD COLUMN document_hash VARCHAR(64) NULL"),
                ("storage_fingerprint", "ALTER TABLE policy_documents ADD COLUMN storage_fingerprint VARCHAR(128) NULL"),
                ("metadata_version", "ALTER TABLE policy_documents ADD COLUMN metadata_version VARCHAR(32) NOT NULL DEFAULT 'v9'"),
            ):
                if column_name not in current_columns:
                    connection.execute(text(ddl))

            if "embedding_status" not in current_columns:
                connection.execute(
                    text(
                        f"ALTER TABLE policy_documents ADD COLUMN embedding_status VARCHAR(50) NOT NULL DEFAULT '{DOCUMENT_STATUS_INDEXING}'"
                    )
                )
            else:
                embedding_status_column = connection.execute(
                    text(
                        "SELECT DATA_TYPE, COLUMN_TYPE "
                        "FROM information_schema.COLUMNS "
                        "WHERE TABLE_SCHEMA = DATABASE() "
                        "AND TABLE_NAME = 'policy_documents' "
                        "AND COLUMN_NAME = 'embedding_status'"
                    )
                ).mappings().first()
                if embedding_status_column and str(embedding_status_column.get("DATA_TYPE") or "").lower() == "enum":
                    connection.execute(
                        text(
                            "ALTER TABLE policy_documents "
                            "MODIFY COLUMN embedding_status VARCHAR(50) NOT NULL DEFAULT 'INDEXING'"
                        )
                    )

            refreshed_columns = _column_names(connection, "policy_documents")

            if "original_filename" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents SET original_filename = filename "
                        "WHERE original_filename IS NULL OR original_filename = ''"
                    )
                )
            if "status" in current_columns and "embedding_status" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents SET embedding_status = status "
                        "WHERE embedding_status IS NULL OR embedding_status = '' OR LOWER(embedding_status) = 'pending'"
                    )
                )
            if "embedding_status" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET embedding_status = CASE "
                        "WHEN LOWER(COALESCE(embedding_status, '')) IN ('active', 'completed', 'embedded', 'ready') THEN 'ACTIVE' "
                        "WHEN LOWER(COALESCE(embedding_status, '')) IN ('indexing', 'pending', 'processing') THEN 'INDEXING' "
                        "WHEN LOWER(COALESCE(embedding_status, '')) = 'deleting' THEN 'DELETING' "
                        "WHEN LOWER(COALESCE(embedding_status, '')) = 'deleted' THEN 'DELETED' "
                        "WHEN LOWER(COALESCE(embedding_status, '')) = 'failed' THEN 'FAILED' "
                        "WHEN COALESCE(chunk_count, 0) > 0 THEN 'ACTIVE' "
                        "ELSE 'INDEXING' END"
                    )
                )
            if "storage_backend" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET storage_backend = CASE "
                        "WHEN storage_backend IS NULL OR storage_backend = '' THEN "
                        "CASE WHEN COALESCE(supabase_url, '') <> '' THEN 'supabase' ELSE 'local' END "
                        "WHEN LOWER(storage_backend) = 'local_fallback' THEN 'local' "
                        "ELSE storage_backend END"
                    )
                )
            if "document_type" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET document_type = CASE "
                        "WHEN document_type IS NULL OR document_type = '' THEN 'policy' "
                        "ELSE LOWER(document_type) END"
                    )
                )
            if "storage_path" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET storage_path = CASE "
                        "WHEN storage_path IS NULL OR storage_path = '' THEN "
                        "CASE "
                        "WHEN COALESCE(filename, '') <> '' THEN filename "
                        "WHEN COALESCE(local_source_path, '') <> '' THEN local_source_path "
                        "ELSE NULL END "
                        "ELSE storage_path END"
                    )
                )
            if "owner_user_id" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET owner_user_id = uploaded_by "
                        "WHERE owner_user_id IS NULL AND uploaded_by IS NOT NULL"
                    )
                )
            if "scope" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET scope = CASE "
                        "WHEN document_type = 'policy' THEN 'company' "
                        "ELSE 'personal' END "
                        "WHERE scope IS NULL OR scope = '' OR LOWER(scope) IN ('policy', 'user_upload')"
                    )
                )
            if "bucket_type" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET bucket_type = CASE "
                        "WHEN document_type = 'policy' THEN 'company' "
                        "ELSE 'personal' END "
                        "WHERE bucket_type IS NULL OR bucket_type = '' OR LOWER(bucket_type) IN ('policy', 'user_upload')"
                    )
                )
            if "upload_status" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET upload_status = CASE "
                        "WHEN upload_status IS NULL OR upload_status = '' THEN 'uploaded' "
                        "ELSE LOWER(upload_status) END"
                    )
                )
            if "mime_type" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET mime_type = 'application/pdf' "
                        "WHERE mime_type IS NULL OR mime_type = ''"
                    )
                )
            if "embedding_version" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET embedding_version = CASE "
                        "WHEN embedding_version IS NULL OR embedding_version = '' THEN COALESCE(embedding_model, :default_embedding_version) "
                        "ELSE embedding_version END"
                    ),
                    {
                        "default_embedding_version": os.getenv(
                            "EMBEDDING_MODEL_NAME",
                            "sentence-transformers/all-MiniLM-L6-v2",
                        ),
                    },
                )
            if "storage_fingerprint" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET storage_fingerprint = CASE "
                        "WHEN storage_fingerprint IS NULL OR storage_fingerprint = '' THEN "
                        "LEFT(COALESCE(document_hash, storage_path, local_source_path, filename, ''), 128) "
                        "ELSE storage_fingerprint END"
                    )
                )
            if "metadata_version" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET metadata_version = 'v9' "
                        "WHERE metadata_version IS NULL OR metadata_version = ''"
                    )
                )
            if "vector_collection" in refreshed_columns:
                connection.execute(
                    text(
                        "UPDATE policy_documents "
                        "SET vector_collection = :coll "
                        "WHERE vector_collection IS NULL OR vector_collection = ''"
                    ),
                    {"coll": os.getenv("QDRANT_COLLECTION_NAME", "documents")},
                )

            for index_name, ddl in (
                ("ix_policy_documents_storage_path", "CREATE INDEX ix_policy_documents_storage_path ON policy_documents (storage_path(255))"),
                ("ix_policy_documents_owner_user_id", "CREATE INDEX ix_policy_documents_owner_user_id ON policy_documents (owner_user_id)"),
                ("ix_policy_documents_scope", "CREATE INDEX ix_policy_documents_scope ON policy_documents (scope)"),
                ("ix_policy_documents_bucket_type", "CREATE INDEX ix_policy_documents_bucket_type ON policy_documents (bucket_type)"),
                ("ix_policy_documents_upload_status", "CREATE INDEX ix_policy_documents_upload_status ON policy_documents (upload_status)"),
                ("ix_policy_documents_storage_fingerprint", "CREATE INDEX ix_policy_documents_storage_fingerprint ON policy_documents (storage_fingerprint)"),
            ):
                _ensure_index(connection, table_name="policy_documents", index_name=index_name, ddl=ddl)

            try:
                _ensure_index(
                    connection,
                    table_name="policy_documents",
                    index_name="ux_policy_documents_hash_tenant_scope_owner",
                    ddl=(
                        "CREATE UNIQUE INDEX ux_policy_documents_hash_tenant_scope_owner "
                        "ON policy_documents (document_hash, tenant_id, scope, owner_user_id)"
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "policy_documents unique checksum constraint was deferred; "
                    "existing duplicate rows must be cleaned before the index can be created: %s",
                    exc,
                )

    Base.metadata.create_all(bind=engine, tables=[HrRequest.__table__, HrReply.__table__])

    if inspect(engine).has_table("hr_requests"):
        with engine.begin() as connection:
            hr_request_columns = _column_names(connection, "hr_requests")
            for column_name, ddl in (
                ("public_id", "ALTER TABLE hr_requests ADD COLUMN public_id VARCHAR(120) NULL"),
                ("requester_key", "ALTER TABLE hr_requests ADD COLUMN requester_key VARCHAR(255) NOT NULL DEFAULT ''"),
                ("metadata_payload", "ALTER TABLE hr_requests ADD COLUMN metadata_payload TEXT NULL"),
                ("tenant_id", "ALTER TABLE hr_requests ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"),
            ):
                if column_name not in hr_request_columns:
                    connection.execute(text(ddl))

            if "public_id" in _column_names(connection, "hr_requests"):
                connection.execute(
                    text(
                        "UPDATE hr_requests "
                        "SET public_id = CONCAT('hrreq:', CAST(id AS CHAR)) "
                        "WHERE public_id IS NULL OR public_id = ''"
                    )
                )
            if "requester_key" in _column_names(connection, "hr_requests"):
                connection.execute(
                    text(
                        "UPDATE hr_requests "
                        "SET requester_key = CASE "
                        "WHEN requester_key IS NULL OR requester_key = '' THEN CAST(requester_id AS CHAR) "
                        "ELSE requester_key END"
                    )
                )
            _ensure_index(
                connection,
                table_name="hr_requests",
                index_name="ix_hr_requests_public_id",
                ddl="CREATE UNIQUE INDEX ix_hr_requests_public_id ON hr_requests (public_id)",
            )

    if inspect(engine).has_table("hr_replies"):
        with engine.begin() as connection:
            hr_reply_columns = _column_names(connection, "hr_replies")
            for column_name, ddl in (
                ("event_type", "ALTER TABLE hr_replies ADD COLUMN event_type VARCHAR(32) NOT NULL DEFAULT 'reply'"),
                ("status_value", "ALTER TABLE hr_replies ADD COLUMN status_value VARCHAR(50) NULL"),
                ("metadata_payload", "ALTER TABLE hr_replies ADD COLUMN metadata_payload TEXT NULL"),
            ):
                if column_name not in hr_reply_columns:
                    connection.execute(text(ddl))
            _ensure_index(
                connection,
                table_name="hr_replies",
                index_name="ix_hr_replies_event_type",
                ddl="CREATE INDEX ix_hr_replies_event_type ON hr_replies (event_type)",
            )

    try:
        _backfill_legacy_hr_workflows()
    except Exception:
        # Safe migration only: leave legacy rows untouched if the backfill hits malformed data.
        pass


def get_db():

    db=SessionLocal()

    try:

        yield db

    finally:

        db.close()
