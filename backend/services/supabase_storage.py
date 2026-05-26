import logging
import re
import time
from concurrent.futures import Future
from functools import lru_cache
from pathlib import Path
from threading import RLock
from urllib.parse import quote, unquote, urlparse

import requests

from backend.config import (
    MAX_PDF_SIZE_BYTES,
    POLICYGPT_OFFLINE_MODE,
    SUPABASE_BUCKET,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_SYNC_ENABLED,
    SUPABASE_URL,
)
from backend.services.runtime_cache import TTLRuntimeCache, build_runtime_cache_key

logger = logging.getLogger(__name__)

try:
    from supabase import Client, create_client
    SUPABASE_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback path when dependency is absent
    Client = None
    create_client = None
    SUPABASE_AVAILABLE = False


class SupabaseStorageError(Exception):
    """Raised when the Supabase storage flow cannot complete."""


SIGNED_URL_TTL_SECONDS = 55 * 60
_SUPABASE_FILE_LIST_LOCK = RLock()
_SUPABASE_FILE_LIST_CACHE = {"loaded": False, "loaded_at": 0.0, "value": tuple()}
_SUPABASE_BUCKET_VALIDATION = {"checked": False, "connected": False, "detail": "", "checked_at": 0.0}
_SUPABASE_DISABLED_WARNED = False
_SIGNED_URL_CACHE = TTLRuntimeCache(
    ttl_seconds=max(int(SIGNED_URL_TTL_SECONDS), 600),
    max_items=1024,
)
_SIGNED_URL_LOCK = RLock()
_SIGNED_URL_INFLIGHT: dict[str, Future] = {}


def _log_supabase_disabled_once() -> None:
    global _SUPABASE_DISABLED_WARNED
    if _SUPABASE_DISABLED_WARNED:
        return
    _SUPABASE_DISABLED_WARNED = True
    logger.warning("SUPABASE_DISABLED | dependency_missing=true")


if not SUPABASE_AVAILABLE:
    _log_supabase_disabled_once()


def supabase_diagnostics() -> dict[str, object]:
    cached_items = get_cached_pdf_list() if has_cached_pdf_list() else []
    return {
        "bucket": SUPABASE_BUCKET,
        "offline_mode": bool(POLICYGPT_OFFLINE_MODE),
        "sync_enabled": bool(SUPABASE_SYNC_ENABLED),
        "url_configured": bool(str(SUPABASE_URL or "").strip()),
        "service_role_configured": bool(str(SUPABASE_SERVICE_ROLE_KEY or "").strip()),
        "client_library_available": create_client is not None,
        "cache_loaded": has_cached_pdf_list(),
        "cached_object_count": len(cached_items),
    }


def _validate_pdf_filename(file_name: str) -> str:
    safe_name = Path(file_name or "").name.strip()

    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF uploads are supported.")

    return safe_name


def _validate_pdf_payload(file_bytes: bytes):
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        raise ValueError("Uploaded PDF exceeds the 50 MB size limit.")

def _strip_timestamp_prefix(name: str) -> str:
    """Remove a leading 13-digit millisecond-epoch timestamp prefix (e.g. '1775061155301_')."""
    import re as _re
    return _re.sub(r"^\d{13}_", "", name)


def _build_storage_name(file_name: str) -> str:
    source = _validate_pdf_filename(file_name)
    # Strip any existing timestamp prefix to avoid double-prefixing on re-upload.
    clean_source = _strip_timestamp_prefix(Path(source).name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(clean_source).stem).strip("._")
    stem = stem or "policy_document"
    timestamp = int(time.time() * 1000)
    return f"{timestamp}_{stem}.pdf"


def _normalize_public_url(public_url) -> str:
    if isinstance(public_url, str):
        return public_url.strip()

    if isinstance(public_url, dict):
        data = public_url.get("data")
        if isinstance(data, dict):
            resolved = data.get("publicUrl") or data.get("publicURL")
            if resolved:
                return str(resolved).strip()

        resolved = public_url.get("publicUrl") or public_url.get("publicURL") or public_url.get("signedURL")
        if resolved:
            return str(resolved).strip()

    resolved = getattr(public_url, "publicUrl", None) or getattr(public_url, "publicURL", None)
    return str(resolved).strip() if resolved else ""


def _normalize_signed_url(signed_url) -> str:
    if isinstance(signed_url, str):
        return signed_url.strip()

    if isinstance(signed_url, dict):
        data = signed_url.get("data")
        if isinstance(data, dict):
            resolved = (
                data.get("signedURL")
                or data.get("signedUrl")
                or data.get("signed_url")
                or data.get("signedPath")
            )
            if resolved:
                return str(resolved).strip()

        resolved = (
            signed_url.get("signedURL")
            or signed_url.get("signedUrl")
            or signed_url.get("signed_url")
            or signed_url.get("signedPath")
        )
        if resolved:
            return str(resolved).strip()

    return ""


def _is_valid_http_url(value: str) -> bool:
    parsed = urlparse((value or "").strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _is_supabase_storage_url(value: str) -> bool:
    parsed = urlparse((value or "").strip())
    base_host = urlparse((SUPABASE_URL or "").strip()).netloc
    return bool(parsed.netloc and base_host and parsed.netloc == base_host and "/storage/v1/object/" in parsed.path)


def _fallback_public_url(file_name: str) -> str:
    base_url = (SUPABASE_URL or "").rstrip("/")
    encoded_name = quote(file_name, safe="/._-")
    return f"{base_url}/storage/v1/object/public/{SUPABASE_BUCKET}/{encoded_name}"


def _authenticated_object_url(file_name: str) -> str:
    base_url = (SUPABASE_URL or "").rstrip("/")
    encoded_name = quote(file_name, safe="/._-")
    return f"{base_url}/storage/v1/object/authenticated/{SUPABASE_BUCKET}/{encoded_name}"


def get_storage_auth_headers() -> dict[str, str]:
    if not SUPABASE_SERVICE_ROLE_KEY:
        return {}

    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
    }


def _extract_storage_object_path(url_or_path: str) -> str:
    raw_value = str(url_or_path or "").strip()

    if not raw_value:
        return ""

    parsed = urlparse(raw_value)

    if parsed.scheme not in {"http", "https"}:
        return raw_value

    path_parts = [part for part in parsed.path.split("/") if part]
    markers = {"public", "authenticated", "sign"}

    for index, part in enumerate(path_parts):
        if part in markers and len(path_parts) > index + 1 and path_parts[index + 1] == SUPABASE_BUCKET:
            return unquote("/".join(path_parts[index + 2:]))

    return ""


def _resolve_public_url(client, file_name: str) -> str:
    raw_public_url = client.storage.from_(SUPABASE_BUCKET).get_public_url(file_name)
    public_url = _normalize_public_url(raw_public_url)

    if not public_url:
        logger.warning("Supabase get_public_url returned an empty value for %s", file_name)
        public_url = _fallback_public_url(file_name)

    if not _is_valid_http_url(public_url):
        logger.warning("Supabase returned an invalid public URL for %s: %s", file_name, public_url)
        public_url = _fallback_public_url(file_name)

    return public_url


def _resolve_signed_url(client, file_name: str) -> str:
    _ = client
    return create_signed_url(file_name, SIGNED_URL_TTL_SECONDS)


def _signed_url_cache_key(*, document_id: str = "", storage_path: str = "") -> str:
    return build_runtime_cache_key(
        document_id=str(document_id or "").strip(),
        storage_path=str(storage_path or "").strip().replace("\\", "/"),
        bucket=SUPABASE_BUCKET,
    )


def create_signed_url(path: str, expires_in: int = 3600, *, document_id: str = "") -> str:
    storage_path = _extract_storage_object_path(path) or str(path or "").strip().replace("\\", "/")
    if not storage_path:
        return ""

    cache_key = _signed_url_cache_key(document_id=document_id, storage_path=storage_path)
    cached_url = _SIGNED_URL_CACHE.get(cache_key)
    if cached_url:
        logger.debug("SIGNED_URL_CACHE_HIT | document_id=%s storage_path=%s", document_id, storage_path)
        return str(cached_url)

    owner = False
    with _SIGNED_URL_LOCK:
        cached_url = _SIGNED_URL_CACHE.get(cache_key)
        if cached_url:
            return str(cached_url)
        future = _SIGNED_URL_INFLIGHT.get(cache_key)
        if future is None:
            future = Future()
            _SIGNED_URL_INFLIGHT[cache_key] = future
            owner = True

    if not owner:
        try:
            return str(future.result(timeout=30) or "")
        except Exception:
            logger.warning(
                "Supabase signed URL in-flight wait failed for %s",
                storage_path,
                exc_info=True,
            )
            return ""

    try:
        client = _get_client()
        raw_signed_url = client.storage.from_(SUPABASE_BUCKET).create_signed_url(
            storage_path,
            int(expires_in or 3600),
        )
    except Exception:
        logger.warning(
            "Supabase signed URL generation failed for %s",
            storage_path,
            exc_info=True,
        )
        with _SIGNED_URL_LOCK:
            future.set_result("")
            _SIGNED_URL_INFLIGHT.pop(cache_key, None)
        return ""

    signed_url = _normalize_signed_url(raw_signed_url)
    if not signed_url:
        with _SIGNED_URL_LOCK:
            future.set_result("")
            _SIGNED_URL_INFLIGHT.pop(cache_key, None)
        return ""

    if signed_url.startswith("/"):
        resolved_url = f"{SUPABASE_URL.rstrip('/')}{signed_url}"
    else:
        resolved_url = signed_url if _is_valid_http_url(signed_url) else ""

    if resolved_url:
        _SIGNED_URL_CACHE.set(cache_key, resolved_url)

    with _SIGNED_URL_LOCK:
        future.set_result(resolved_url)
        _SIGNED_URL_INFLIGHT.pop(cache_key, None)

    return resolved_url


def _normalize_storage_list(items) -> tuple:
    return tuple(items or ())


def _set_cached_pdf_list(items) -> list:
    normalized_items = _normalize_storage_list(items)
    with _SUPABASE_FILE_LIST_LOCK:
        _SUPABASE_FILE_LIST_CACHE["loaded"] = True
        _SUPABASE_FILE_LIST_CACHE["loaded_at"] = time.time()
        _SUPABASE_FILE_LIST_CACHE["value"] = normalized_items
    return list(normalized_items)


def get_cached_pdf_list() -> list:
    with _SUPABASE_FILE_LIST_LOCK:
        if not _SUPABASE_FILE_LIST_CACHE["loaded"]:
            return []
        return list(_SUPABASE_FILE_LIST_CACHE["value"])


def has_cached_pdf_list() -> bool:
    with _SUPABASE_FILE_LIST_LOCK:
        return bool(_SUPABASE_FILE_LIST_CACHE["loaded"])


def refresh_pdf_list_cache() -> list:
    client = _get_client()

    try:
        items = client.storage.from_(SUPABASE_BUCKET).list()
    except Exception as exc:
        diagnostics = supabase_diagnostics()
        logger.warning(
            "SUPABASE_BUCKET_LIST_FAILED | bucket=%s sync_enabled=%s offline_mode=%s "
            "url_configured=%s service_role_configured=%s cache_loaded=%s error=%s",
            diagnostics["bucket"],
            diagnostics["sync_enabled"],
            diagnostics["offline_mode"],
            diagnostics["url_configured"],
            diagnostics["service_role_configured"],
            diagnostics["cache_loaded"],
            str(exc)[:300],
            exc_info=True,
        )
        raise SupabaseStorageError(
            f"Supabase list failed for bucket '{SUPABASE_BUCKET}': {str(exc)[:300]}"
        ) from exc

    return _set_cached_pdf_list(items)


def validate_supabase_connection(*, force_refresh: bool = False) -> dict[str, object]:
    if not force_refresh and _SUPABASE_BUCKET_VALIDATION["checked"]:
        return dict(_SUPABASE_BUCKET_VALIDATION)

    diagnostics = supabase_diagnostics()
    result = {
        "checked": True,
        "connected": False,
        "detail": "",
        "checked_at": time.time(),
        "backend": "supabase" if SUPABASE_SYNC_ENABLED and not POLICYGPT_OFFLINE_MODE else "local",
        **diagnostics,
    }

    if POLICYGPT_OFFLINE_MODE or not SUPABASE_SYNC_ENABLED:
        result.update(
            {
                "connected": False,
                "detail": "Supabase disabled; local storage mode is explicit.",
            }
        )
        _SUPABASE_BUCKET_VALIDATION.update(result)
        logger.info(
            "STORAGE_BACKEND_STATUS | backend=local supabase_connected=false detail=%s",
            result["detail"],
        )
        return dict(result)

    if create_client is None:
        result.update(
            {
                "connected": False,
                "detail": "Supabase client library is not installed.",
                "dependency_missing": True,
            }
        )
        _SUPABASE_BUCKET_VALIDATION.update(result)
        _log_supabase_disabled_once()
        return dict(result)

    try:
        client = _get_client()
        buckets = client.storage.list_buckets()
        bucket_names = {
            str((bucket.get("name") if isinstance(bucket, dict) else getattr(bucket, "name", "")) or "").strip()
            for bucket in buckets or []
        }
        if SUPABASE_BUCKET and SUPABASE_BUCKET not in bucket_names:
            raise SupabaseStorageError(f"Supabase bucket '{SUPABASE_BUCKET}' was not returned by list_buckets().")
        result.update(
            {
                "connected": True,
                "bucket_count": len(bucket_names),
                "signed_url_checked": False,
                "signed_url_ready": False,
                "detail": "Supabase storage validated with list_buckets().",
            }
        )
        logger.info(
            "STORAGE_BACKEND_STATUS | backend=supabase supabase_connected=true bucket=%s bucket_count=%s",
            SUPABASE_BUCKET,
            len(bucket_names),
        )
        try:
            from backend.core.rag import log_event

            log_event(
                "SUPABASE_CONNECTED",
                backend="supabase",
                bucket=SUPABASE_BUCKET,
                bucket_count=len(bucket_names),
            )
        except Exception:
            logger.debug("SUPABASE_CONNECTED structured log failed", exc_info=True)
    except Exception as exc:
        result.update({"connected": False, "detail": str(exc)[:300]})
        logger.error(
            "STORAGE_BACKEND_STATUS | backend=supabase supabase_connected=false bucket=%s error=%s",
            SUPABASE_BUCKET,
            str(exc)[:300],
            exc_info=True,
        )

    _SUPABASE_BUCKET_VALIDATION.update(result)
    return dict(result)


def _update_cached_pdf_item(file_name: str, *, present: bool):
    normalized_name = str(file_name or "").strip()
    if not normalized_name:
        return

    with _SUPABASE_FILE_LIST_LOCK:
        if not _SUPABASE_FILE_LIST_CACHE["loaded"]:
            return

        current_items = list(_SUPABASE_FILE_LIST_CACHE["value"])
        filtered_items = []
        found = False

        for item in current_items:
            item_name = ""
            if isinstance(item, dict):
                item_name = str(
                    item.get("name")
                    or item.get("filename")
                    or item.get("path")
                    or item.get("Key")
                    or ""
                ).strip()
            else:
                item_name = str(getattr(item, "name", None) or item or "").strip()

            if Path(item_name).name == normalized_name:
                found = True
                if not present:
                    continue

            filtered_items.append(item)

        if present and not found:
            filtered_items.append({"name": normalized_name})

        _SUPABASE_FILE_LIST_CACHE["loaded_at"] = time.time()
        _SUPABASE_FILE_LIST_CACHE["value"] = tuple(filtered_items)


@lru_cache(maxsize=1)
def _get_client():
    if create_client is None:
        _log_supabase_disabled_once()
        raise SupabaseStorageError("Supabase client library is not installed.")

    if not SUPABASE_SYNC_ENABLED:
        if POLICYGPT_OFFLINE_MODE:
            raise SupabaseStorageError("Supabase storage is disabled because offline mode is enabled.")
        raise SupabaseStorageError("Supabase storage is not configured.")

    try:
        return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    except Exception as exc:
        logger.exception("Supabase client initialization failed.")
        raise SupabaseStorageError("Supabase client initialization failed.") from exc


def resolve_storage_download_target(url_or_path: str, file_name: str = "") -> dict[str, object]:
    source_url = str(url_or_path or "").strip()

    if not _is_supabase_storage_url(source_url):
        return {
            "storage_path": "",
            "headers": {},
            "urls": [source_url] if _is_valid_http_url(source_url) else [],
        }

    storage_path = _extract_storage_object_path(source_url) or _validate_pdf_filename(file_name or url_or_path)
    authenticated_url = _authenticated_object_url(storage_path)
    public_url = _fallback_public_url(storage_path)
    signed_url = ""

    try:
        client = _get_client()
        signed_url = _resolve_signed_url(client, storage_path)
        public_url = _resolve_public_url(client, storage_path)
    except SupabaseStorageError:
        if create_client is None:
            _log_supabase_disabled_once()
        else:
            logger.warning(
                "Supabase client unavailable while resolving download target for %s; using URL fallback only.",
                storage_path,
            )

    urls = []
    seen = set()

    for candidate in [signed_url, source_url, authenticated_url, public_url]:
        normalized_candidate = str(candidate or "").strip()

        if not normalized_candidate or normalized_candidate in seen:
            continue

        if _is_valid_http_url(normalized_candidate):
            urls.append(normalized_candidate)
            seen.add(normalized_candidate)

    return {
        "storage_path": storage_path,
        "headers": get_storage_auth_headers(),
        "urls": urls,
    }


def _upload_response_is_valid(upload_response, expected_name: str) -> bool:
    if upload_response is None:
        return True

    if isinstance(upload_response, dict):
        if upload_response.get("error"):
            return False

        resolved_name = (
            upload_response.get("path")
            or upload_response.get("fullPath")
            or upload_response.get("full_path")
            or upload_response.get("Key")
        )
        if resolved_name:
            return Path(str(resolved_name)).name == expected_name

        return True

    response_error = getattr(upload_response, "error", None)
    if response_error:
        return False

    resolved_name = (
        getattr(upload_response, "path", None)
        or getattr(upload_response, "fullPath", None)
        or getattr(upload_response, "full_path", None)
        or getattr(upload_response, "key", None)
    )
    if resolved_name:
        return Path(str(resolved_name)).name == expected_name

    return True


def upload_pdf(file_bytes: bytes, file_name: str):
    original_name = _validate_pdf_filename(file_name)
    _validate_pdf_payload(file_bytes)

    storage_name = _build_storage_name(original_name)
    client = _get_client()

    try:
        upload_response = client.storage.from_(SUPABASE_BUCKET).upload(
            path=storage_name,
            file=file_bytes,
            file_options={
                "content-type": "application/pdf",
                "upsert": False,
            },
        )
        if not _upload_response_is_valid(upload_response, storage_name):
            raise SupabaseStorageError("Supabase upload response did not confirm the stored file.")
        public_url = _resolve_public_url(client, storage_name) or _authenticated_object_url(storage_name)
    except Exception as exc:
        logger.exception("Supabase upload failed for %s", original_name)
        raise SupabaseStorageError("Supabase upload failed.") from exc

    if not public_url:
        raise SupabaseStorageError("Supabase did not return a storage URL.")

    _update_cached_pdf_item(storage_name, present=True)

    return {
        "original_filename": original_name,
        "filename": storage_name,
        "public_url": public_url,
    }


def delete_pdf(file_name: str):
    target_name = _validate_pdf_filename(file_name)
    client = _get_client()

    try:
        client.storage.from_(SUPABASE_BUCKET).remove([target_name])
        _update_cached_pdf_item(target_name, present=False)
        logger.info(
            "DOCUMENT_DELETED | storage_backend=supabase filename=%s bucket=%s",
            target_name,
            SUPABASE_BUCKET,
        )
    except Exception as exc:
        logger.exception("Supabase delete failed for %s", target_name)
        raise SupabaseStorageError("Supabase delete failed.") from exc


def list_pdfs(*, force_refresh: bool = False):
    if force_refresh:
        return refresh_pdf_list_cache()

    if has_cached_pdf_list():
        return get_cached_pdf_list()

    return refresh_pdf_list_cache()


def download_pdf_bytes(file_name: str) -> bytes:
    storage_name = str(file_name or "").strip().replace("\\", "/")
    if not storage_name or not Path(storage_name).name.lower().endswith(".pdf"):
        raise ValueError("Only PDF downloads are supported.")
    candidate_urls: list[str] = []

    try:
        client = _get_client()
        signed_url = _resolve_signed_url(client, storage_name)
        public_url = _resolve_public_url(client, storage_name)
    except Exception as exc:
        raise SupabaseStorageError(f"Supabase download preparation failed for {storage_name}.") from exc

    for candidate in (signed_url, public_url, _authenticated_object_url(storage_name), _fallback_public_url(storage_name)):
        normalized_candidate = str(candidate or "").strip()
        if normalized_candidate and normalized_candidate not in candidate_urls:
            candidate_urls.append(normalized_candidate)

    headers = get_storage_auth_headers()
    last_error: Exception | None = None

    for candidate_url in candidate_urls:
        try:
            response = requests.get(
                candidate_url,
                headers=headers,
                timeout=(10, 60),
            )
            if response.status_code != 200:
                raise RuntimeError(f"Supabase download returned HTTP {response.status_code}")
            file_bytes = bytes(response.content or b"")
            if not file_bytes:
                raise RuntimeError("Supabase download returned an empty file.")
            if file_bytes[:4] != b"%PDF":
                raise RuntimeError("Supabase download did not return a PDF payload.")
            return file_bytes
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Supabase byte download failed for %s via %s",
                storage_name,
                candidate_url,
                exc_info=True,
            )

    raise SupabaseStorageError(f"Supabase download failed for {storage_name}: {last_error}") from last_error


def supabase_runtime_status(*, force_refresh: bool = False) -> dict[str, object]:
    diagnostics = supabase_diagnostics()

    if POLICYGPT_OFFLINE_MODE:
        return {
            "status": "disabled",
            "configured": False,
            **diagnostics,
            "detail": "Offline mode is enabled.",
            "ready": True,
            "supabase_connected": False,
            "storage_backend": "local",
        }

    if not SUPABASE_SYNC_ENABLED:
        return {
            "status": "local_only",
            "configured": False,
            **diagnostics,
            "detail": "Supabase sync is not configured; local document mode remains available.",
            "ready": True,
            "supabase_connected": False,
            "storage_backend": "local",
        }

    if create_client is None:
        _log_supabase_disabled_once()
        return {
            "status": "dependency_missing",
            "configured": True,
            **diagnostics,
            "detail": "supabase is not installed.",
            "ready": False,
            "supabase_connected": False,
            "storage_backend": "supabase",
        }

    if not force_refresh and not has_cached_pdf_list():
        return {
            "status": "pending",
            "configured": True,
            **diagnostics,
            "detail": "Supabase bucket validation is deferred to background maintenance.",
            "ready": False,
            "supabase_connected": bool(_SUPABASE_BUCKET_VALIDATION.get("connected")),
            "storage_backend": "supabase",
        }

    validation = validate_supabase_connection(force_refresh=force_refresh)
    if not bool(validation.get("connected")):
        return {
            "status": "unavailable",
            "configured": True,
            **diagnostics,
            "detail": validation.get("detail") or "Supabase validation failed.",
            "cache_loaded": has_cached_pdf_list(),
            "ready": False,
            "supabase_connected": False,
            "storage_backend": "supabase",
        }

    try:
        items = list_pdfs(force_refresh=force_refresh)
        return {
            "status": "connected",
            "configured": True,
            **diagnostics,
            "object_count": len(items or []),
            "cache_loaded": has_cached_pdf_list(),
            "ready": True,
            "supabase_connected": True,
            "storage_backend": "supabase",
        }
    except SupabaseStorageError as exc:
        return {
            "status": "unavailable",
            "configured": True,
            **diagnostics,
            "detail": str(exc),
            "cache_loaded": has_cached_pdf_list(),
            "ready": False,
            "supabase_connected": False,
            "storage_backend": "supabase",
        }
