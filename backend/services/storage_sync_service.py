import hashlib
import os
from contextvars import ContextVar
from pathlib import Path

from backend.rag.logging_utils import log_event
from backend.services.runtime_cache import TTLRuntimeCache, build_runtime_cache_key
from backend.services.supabase_storage import resolve_storage_download_target

_SOURCE_URL_CACHE = TTLRuntimeCache(
    ttl_seconds=max(int(os.getenv("SOURCE_URL_CACHE_TTL_SECONDS", "600")), 30),
    max_items=max(int(os.getenv("SOURCE_URL_CACHE_MAX_ITEMS", "512")), 32),
)
_REQUEST_STORAGE_CACHE: ContextVar[dict[str, dict[str, str]]] = ContextVar(
    "policygpt_request_storage_cache",
    default={},
)


def _request_storage_cache() -> dict[str, dict[str, str]]:
    cache = _REQUEST_STORAGE_CACHE.get() or {}
    return dict(cache) if isinstance(cache, dict) else {}


def _cache_resolved_urls(cache_key: str, resolved_urls: dict[str, str]) -> dict[str, str]:
    normalized_urls = dict(resolved_urls or {})
    request_cache = _request_storage_cache()
    request_cache[cache_key] = normalized_urls
    _REQUEST_STORAGE_CACHE.set(request_cache)
    _SOURCE_URL_CACHE.set(cache_key, normalized_urls)
    return normalized_urls


def normalize_document_scope(
    *,
    document_type: str | None = None,
    visibility: str | None = None,
    uploaded_by: int | None = None,
):
    normalized_visibility = str(visibility or "").strip().lower()
    normalized_document_type = str(document_type or "").strip().lower()

    if normalized_visibility not in {"company", "private"}:
        normalized_visibility = "company" if normalized_document_type == "policy" else "private"
    if normalized_document_type not in {"policy", "user_upload"}:
        normalized_document_type = "policy" if normalized_visibility == "company" else "user_upload"

    scope = "company" if normalized_document_type == "policy" or normalized_visibility == "company" else "personal"
    bucket_type = "company" if scope == "company" else "personal"

    return {
        "document_type": normalized_document_type,
        "visibility": normalized_visibility,
        "scope": scope,
        "bucket_type": bucket_type,
        "owner_user_id": int(uploaded_by) if scope == "personal" and uploaded_by is not None else None,
    }


def compute_storage_fingerprint(
    *,
    file_bytes: bytes | None = None,
    document_hash: str | None = None,
    stored_filename: str = "",
    local_source_path: str = "",
    storage_path: str = "",
) -> str:
    normalized_hash = str(document_hash or "").strip()
    normalized_storage_path = str(storage_path or "").strip().replace("\\", "/")
    normalized_filename = Path(str(stored_filename or "")).name.strip()
    normalized_local_path = str(local_source_path or "").strip().replace("\\", "/")

    fingerprint_parts = [
        f"hash:{normalized_hash}" if normalized_hash else "",
        f"storage:{normalized_storage_path}" if normalized_storage_path else "",
        f"filename:{normalized_filename}" if normalized_filename else "",
        f"local:{normalized_local_path}" if normalized_local_path else "",
    ]
    canonical_source = "|".join(part for part in fingerprint_parts if part)
    if canonical_source:
        return hashlib.sha256(canonical_source.encode("utf-8")).hexdigest()[:128]

    if file_bytes:
        return hashlib.sha256(file_bytes).hexdigest()[:128]

    return ""


def normalized_storage_path(*, storage_backend: str, stored_filename: str, local_source_path: str = "") -> str:
    normalized_backend = str(storage_backend or "").strip().lower()
    if normalized_backend == "supabase" and str(stored_filename or "").strip():
        return Path(str(stored_filename)).name
    return str(local_source_path or stored_filename or "").strip()


def canonical_document_storage_path(document_record=None, *, fallback_filename: str = "") -> str:
    storage_backend = str(getattr(document_record, "storage_backend", None) or "").strip().lower()
    storage_path = str(
        getattr(document_record, "storage_path", None)
        or getattr(document_record, "filename", None)
        or fallback_filename
        or ""
    ).strip().replace("\\", "/")
    if storage_backend == "supabase" and storage_path:
        return Path(storage_path).name
    return storage_path


def _existing_local_document_path(document_record=None, *, storage_path: str = "", fallback_filename: str = "") -> Path | None:
    candidates = [
        getattr(document_record, "local_source_path", None),
        storage_path,
        getattr(document_record, "storage_path", None),
        getattr(document_record, "filename", None),
        fallback_filename,
    ]

    for candidate in candidates:
        normalized_candidate = str(candidate or "").strip()
        if not normalized_candidate:
            continue
        candidate_path = Path(normalized_candidate)
        if candidate_path.exists():
            return candidate_path

    return None


def resolve_document_urls(document_record=None, *, source_link: str = "", fallback_filename: str = "") -> dict[str, str]:
    document_name = str(
        getattr(document_record, "original_filename", None)
        or getattr(document_record, "filename", None)
        or fallback_filename
        or ""
    ).strip()
    storage_path = canonical_document_storage_path(document_record, fallback_filename=fallback_filename)
    raw_source_link = str(
        source_link
        or getattr(document_record, "url", None)
        or ""
    ).strip()
    local_document_path = _existing_local_document_path(
        document_record,
        storage_path=storage_path,
        fallback_filename=fallback_filename,
    )
    local_route = (
        f"/documents/{getattr(document_record, 'id', '')}/file"
        if getattr(document_record, "id", None)
        else ""
    )
    cache_key = build_runtime_cache_key(
        document_id=str(getattr(document_record, "id", "") or ""),
        storage_backend=str(getattr(document_record, "storage_backend", "") or ""),
        storage_path=storage_path,
        source_link=raw_source_link,
        fallback_filename=fallback_filename,
        local_route=local_route,
    )
    request_cached_urls = _request_storage_cache().get(cache_key)
    if request_cached_urls is not None:
        log_event(
            "STORAGE_RESOLUTION_CACHE_HIT",
            document_id=str(getattr(document_record, "id", "") or ""),
            storage_path=storage_path,
            cache_scope="request",
        )
        return dict(request_cached_urls)

    cached_urls = _SOURCE_URL_CACHE.get(cache_key)
    if cached_urls is not None:
        log_event(
            "STORAGE_RESOLUTION_CACHE_HIT",
            document_id=str(getattr(document_record, "id", "") or ""),
            storage_path=storage_path,
            cache_scope="ttl",
        )
        return _cache_resolved_urls(cache_key, dict(cached_urls))

    if local_document_path is not None and local_route:
        resolved_urls = {
            "document_name": document_name,
            "storage_path": storage_path or str(local_document_path),
            "signed_url": local_route,
            "preview_url": local_route,
        }
        log_event(
            "STORAGE_RESOLUTION",
            document_id=str(getattr(document_record, "id", "") or ""),
            backend=str(getattr(document_record, "storage_backend", "") or "local"),
            storage_path=storage_path or str(local_document_path),
            strategy="backend_file_route_local",
        )
        return _cache_resolved_urls(cache_key, resolved_urls)

    if local_route:
        resolved_urls = {
            "document_name": document_name,
            "storage_path": storage_path,
            "signed_url": local_route,
            "preview_url": local_route,
        }
        log_event(
            "STORAGE_RESOLUTION",
            document_id=str(getattr(document_record, "id", "") or ""),
            backend=str(getattr(document_record, "storage_backend", "") or ""),
            storage_path=storage_path,
            strategy="backend_file_route",
        )
        return _cache_resolved_urls(cache_key, resolved_urls)

    resolved_target = resolve_storage_download_target(
        raw_source_link or storage_path,
        file_name=storage_path or document_name,
    )
    candidate_urls = list(resolved_target.get("urls") or [])
    signed_url = candidate_urls[0] if candidate_urls else raw_source_link
    preview_url = f"/documents/{getattr(document_record, 'id', '')}/file" if getattr(document_record, "id", None) else (signed_url or raw_source_link)

    resolved_urls = {
        "document_name": document_name,
        "storage_path": str(resolved_target.get("storage_path") or storage_path or ""),
        "signed_url": str(signed_url or raw_source_link or ""),
        "preview_url": str(preview_url or signed_url or raw_source_link or ""),
    }
    _cache_resolved_urls(cache_key, resolved_urls)
    log_event(
        "STORAGE_RESOLUTION",
        document_id=str(getattr(document_record, "id", "") or ""),
        backend=str(getattr(document_record, "storage_backend", "") or ""),
        storage_path=resolved_urls["storage_path"],
        strategy="resolved_storage_url",
        url_count=len(candidate_urls),
    )
    return resolved_urls
