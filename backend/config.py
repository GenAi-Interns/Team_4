import os


def _env_str(name: str, default: str = "") -> str:
    return str(os.getenv(name, default) or "").strip()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError, AttributeError):
        return default


RECOMMENDED_PYTHON_SERIES = "3.12"
MIN_SUPPORTED_PYTHON = (3, 10)
UNSUPPORTED_PYTHON_MIN = (3, 14)

SUPABASE_URL = _env_str("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = _env_str("SUPABASE_SERVICE_ROLE_KEY") or _env_str("SUPABASE_KEY")
SUPABASE_KEY = SUPABASE_SERVICE_ROLE_KEY
SUPABASE_BUCKET = _env_str("SUPABASE_BUCKET", "policy-documents")

POLICYGPT_OFFLINE_MODE = _env_bool("POLICYGPT_OFFLINE_MODE", False)
DISABLE_CLOUD_SYNC = _env_bool("POLICYGPT_DISABLE_CLOUD_SYNC", False)
ALLOW_REMOTE_MODEL_DOWNLOADS = (
    not POLICYGPT_OFFLINE_MODE
    and _env_bool("ALLOW_REMOTE_MODEL_DOWNLOADS", True)
)
SUPABASE_SYNC_ENABLED = (
    not POLICYGPT_OFFLINE_MODE
    and not DISABLE_CLOUD_SYNC
    and bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY and SUPABASE_BUCKET)
)

TEMP_FOLDER = _env_str("TEMP_FOLDER", "backend/temp")
LOCAL_MIGRATION_SOURCE = _env_str("LOCAL_MIGRATION_SOURCE", "policies")
MAX_PDF_SIZE_BYTES = _env_int("MAX_PDF_SIZE_BYTES", 50 * 1024 * 1024)

# Re-export the RAG config module for retrieval components that share a common
# `from backend.config import config` import path.
from backend.rag import config as config  # noqa: E402
