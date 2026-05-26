"""
qdrant_resilience.py
====================
Resilient Qdrant access with retry, circuit breaking, and startup-only
collection/index initialization.
"""
from __future__ import annotations

import logging
import os
import random
import threading
import time
import uuid
from typing import Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    SearchParams,
    VectorParams,
)

from backend.core.query_activity import (
    query_active_count,
    query_pause_reason,
    query_pause_sleep_seconds,
    query_traffic_active,
)
from backend.rag.logging_utils import log_event


def _get_metrics():
    try:
        from backend.core.metrics import metrics_collector

        return metrics_collector
    except Exception:
        return None


logger = logging.getLogger(__name__)


def _ei(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (ValueError, TypeError):
        return default


def _ef(name: str, default: float) -> float:
    try:
        return float(str(os.getenv(name, default)).strip())
    except (ValueError, TypeError):
        return default


QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "documents")
QDRANT_VECTOR_SIZE = _ei("QDRANT_VECTOR_SIZE", 384)

BATCH_SIZE = max(1, _ei("QDRANT_BATCH_SIZE", 10))
MAX_ATTEMPTS = min(max(1, _ei("QDRANT_MAX_ATTEMPTS", _ei("QDRANT_MAX_RETRIES", 2))), 2)

WRITE_TIMEOUT_S = _ef("QDRANT_WRITE_TIMEOUT_S", 120.0)
CONNECT_TIMEOUT_S = _ef("QDRANT_CONNECT_TIMEOUT_S", 2.0)
READ_TIMEOUT_S = _ef("QDRANT_READ_TIMEOUT_S", 5.0)
POOL_TIMEOUT_S = _ef("QDRANT_POOL_TIMEOUT_S", 2.0)
RETRY_BACKOFF_BASE_S = _ef("QDRANT_RETRY_BACKOFF_BASE_S", 0.25)
RETRY_BACKOFF_MAX_S = _ef("QDRANT_RETRY_BACKOFF_MAX_S", 1.0)
QDRANT_SEARCH_HNSW_EF = max(16, _ei("QDRANT_SEARCH_HNSW_EF", 64))
QDRANT_POOL_SIZE = max(1, _ei("QDRANT_POOL_SIZE", 16))
QDRANT_KEEPALIVE_CONNECTIONS = max(1, _ei("QDRANT_KEEPALIVE_CONNECTIONS", 8))
QDRANT_KEEPALIVE_EXPIRY_S = _ef("QDRANT_KEEPALIVE_EXPIRY_S", 60.0)

CB_FAILURE_THRESHOLD = _ei("QDRANT_CB_FAILURES", 3)
CB_OPEN_DURATION_S = _ef("QDRANT_CB_OPEN_S", 30.0)
HEALTH_UNHEALTHY_CACHE_S = _ef("QDRANT_HEALTH_UNHEALTHY_CACHE_S", 15.0)

RATE_LIMIT_RPS = _ef("QDRANT_RATE_LIMIT_RPS", 20.0)
COLLECTION_READY = False
PAYLOAD_INDEX_FIELDS = (
    "document_id",
    "tenant_id",
    "scope",
    "bucket_type",
    "owner_id",
    "owner_user_id",
    "uploaded_by",
    "page_number",
    "chunk_index",
    "chunk_fingerprint",
)
PAYLOAD_INDEX_SCHEMAS = {
    "document_id": PayloadSchemaType.INTEGER,
    "owner_user_id": PayloadSchemaType.INTEGER,
    "page_number": PayloadSchemaType.INTEGER,
    "chunk_index": PayloadSchemaType.INTEGER,
}


def _normalize_indexed_value(field_name: str, value):
    if str(field_name or "").strip() in PAYLOAD_INDEX_SCHEMAS:
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return value
    return str(value).strip()


def _payload_schema_value(schema_entry) -> str:
    raw_value = getattr(schema_entry, "data_type", None) or getattr(schema_entry, "type", None) or schema_entry
    return str(raw_value or "").split(".")[-1].strip().lower()


def _payload_schema_matches(schema_entry, expected_schema: PayloadSchemaType) -> bool:
    existing = _payload_schema_value(schema_entry)
    expected = str(expected_schema).split(".")[-1].strip().lower()
    return bool(existing and expected and existing == expected)


def _is_invalid_filter_schema(exc: Exception) -> bool:
    error_text = str(exc).lower()
    return "index required but not found" in error_text


def _is_transient(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "10054",
            "10061",
            "readtimeout",
            "writetimeout",
            "connecttimeout",
            "timed out",
            "connection reset",
            "connection aborted",
            "connection closed",
            "remotedisconnected",
            "broken pipe",
            "econnreset",
            "timeout",
        )
    )


def _is_ssl_timeout(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "handshake operation timed out" in msg or "_ssl.c" in msg or "connecttimeout" in msg


def _backoff(attempt: int) -> float:
    base = max(RETRY_BACKOFF_BASE_S, 0.01)
    cap = max(RETRY_BACKOFF_MAX_S, base)
    delay = min(cap, base * (2 ** max(0, attempt)))
    return delay + random.uniform(0.0, delay * 0.35)


def _is_read_operation(operation: str) -> bool:
    return str(operation or "").strip().lower() in {
        "count",
        "get_payload_schema",
        "payload_value_exists",
        "retrieve",
        "scroll",
        "search",
    }


def _should_reset_client(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "10054",
            "10061",
            "connection reset",
            "connection aborted",
            "connection closed",
            "remotedisconnected",
            "broken pipe",
            "econnreset",
            "handshake operation timed out",
            "_ssl.c",
            "connecttimeout",
        )
    )


def _wait_for_query_idle(operation: str, *, batch_id: str = "", document_id: str = "") -> None:
    while query_traffic_active():
        sleep_s = query_pause_sleep_seconds()
        log_event(
            "QDRANT_WRITE_PAUSED",
            operation=operation,
            batch_id=batch_id,
            document_id=document_id,
            reason=query_pause_reason() or "query_active",
            active_queries=query_active_count(),
            sleep_s=sleep_s,
        )
        time.sleep(sleep_s)


class _TokenBucket:
    def __init__(self, rate: float) -> None:
        self._rate = max(rate, 0.1)
        self._tokens = self._rate
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._last = now
                self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_for = (1.0 - self._tokens) / self._rate
            time.sleep(wait_for)


class _CircuitBreaker:
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(self, failure_threshold: int, open_duration_s: float) -> None:
        self._threshold = failure_threshold
        self._open_dur = open_duration_s
        self._state = self.CLOSED
        self._failure_count = 0
        self._open_since = 0.0
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._state == self.OPEN:
                if time.monotonic() - self._open_since >= self._open_dur:
                    self._state = self.HALF_OPEN
                    log_event("CIRCUIT_BREAKER", state="HALF_OPEN", action="probing")
                    return False
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            if self._state == self.HALF_OPEN:
                log_event("CIRCUIT_BREAKER", state="CLOSED", action="recovered")
            self._state = self.CLOSED
            self._failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= self._threshold and self._state != self.OPEN:
                self._state = self.OPEN
                self._open_since = time.monotonic()
                log_event(
                    "CIRCUIT_BREAKER",
                    state="OPEN",
                    failure_count=self._failure_count,
                    open_duration_s=self._open_dur,
                )

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count


class QdrantResilience:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client: QdrantClient | None = None
        self._cb = _CircuitBreaker(CB_FAILURE_THRESHOLD, CB_OPEN_DURATION_S)
        self._bucket = _TokenBucket(RATE_LIMIT_RPS)
        self._health_lock = threading.Lock()
        self._unhealthy_until = 0.0
        self._last_failure_detail = ""
        self._request_id_counter = 0
        self._payload_indexes_ready = False
        self._payload_index_lock = threading.Lock()
        self._collection_init_lock = threading.Lock()
        self._collection_init_done = False

    def _make_client(self) -> QdrantClient:
        client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=max(1, int(READ_TIMEOUT_S)),
            check_compatibility=False,
            limits=httpx.Limits(
                max_connections=QDRANT_POOL_SIZE,
                max_keepalive_connections=min(QDRANT_KEEPALIVE_CONNECTIONS, QDRANT_POOL_SIZE),
                keepalive_expiry=QDRANT_KEEPALIVE_EXPIRY_S,
            ),
            headers={"Connection": "keep-alive"},
        )
        self._apply_http_timeouts(client)
        return client

    def _apply_http_timeouts(self, client: QdrantClient) -> None:
        timeout = httpx.Timeout(
            timeout=READ_TIMEOUT_S,
            connect=CONNECT_TIMEOUT_S,
            read=READ_TIMEOUT_S,
            write=WRITE_TIMEOUT_S,
            pool=POOL_TIMEOUT_S,
        )
        try:
            api_client = client._client.openapi_client.client  # type: ignore[attr-defined]
            api_client._client.timeout = timeout  # type: ignore[attr-defined]
        except Exception:
            logger.debug("Could not apply granular Qdrant HTTP timeouts.", exc_info=True)

    def _get_client(self) -> QdrantClient:
        with self._lock:
            if self._client is None:
                self._client = self._make_client()
            return self._client

    def _reset_client(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    logger.debug("Qdrant client close failed during reset.", exc_info=True)
            self._client = None

    def _mark_unhealthy(self, exc: Exception) -> None:
        until = time.monotonic() + HEALTH_UNHEALTHY_CACHE_S
        with self._health_lock:
            self._unhealthy_until = max(self._unhealthy_until, until)
            self._last_failure_detail = str(exc)[:300]

    def _clear_unhealthy(self) -> None:
        with self._health_lock:
            self._unhealthy_until = 0.0
            self._last_failure_detail = ""

    def _recently_unhealthy(self) -> tuple[bool, float, str]:
        with self._health_lock:
            remaining = self._unhealthy_until - time.monotonic()
            if remaining > 0:
                return True, remaining, self._last_failure_detail
            return False, 0.0, ""

    def _call(
        self,
        operation: str,
        fn,
        *args,
        document_id: str = "",
        allow_unfiltered: bool = False,
        batch_id: str = "",
        **kwargs,
    ) -> Any:
        del allow_unfiltered

        if _is_read_operation(operation):
            unhealthy, remaining_s, detail = self._recently_unhealthy()
            if unhealthy:
                if "index required but not found" in str(detail).lower():
                    self._clear_unhealthy()
                    log_event(
                        "INVALID_QDRANT_FILTER_SCHEMA",
                        operation=operation,
                        error=str(detail)[:300],
                        request_id="health-cache",
                        document_id=document_id,
                        batch_id=batch_id,
                    )
                    if operation in {"count", "payload_value_exists"}:
                        return 0
                    return []
                log_event(
                    "QDRANT_HEALTH_CACHE_SKIP",
                    operation=operation,
                    unhealthy_for_s=round(remaining_s, 2),
                    document_id=document_id,
                    batch_id=batch_id,
                    last_error=detail,
                )
                raise RuntimeError(
                    f"[QDRANT_RECENTLY_UNHEALTHY] Skipping {operation}; "
                    f"health cache expires in {remaining_s:.1f}s."
                )

        if self._cb.is_open:
            raise RuntimeError(
                f"[CIRCUIT_OPEN] Qdrant circuit breaker is OPEN; skipping {operation}. "
                f"Will retry in about {CB_OPEN_DURATION_S}s."
            )

        with self._lock:
            self._request_id_counter += 1
            req_id = self._request_id_counter
        request_id = f"{operation}:{req_id}"

        last_exc: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            if self._cb.is_open:
                raise RuntimeError(
                    f"[CIRCUIT_OPEN] Qdrant circuit breaker is OPEN; skipping {operation}. "
                    f"Will retry in about {CB_OPEN_DURATION_S}s."
                )

            self._bucket.acquire()
            try:
                client = self._get_client()
                result = fn(client, *args, **kwargs)
                self._cb.record_success()
                if attempt > 0:
                    log_event(
                        "QDRANT_RETRY_SUCCESS",
                        operation=operation,
                        attempt=attempt,
                        request_id=request_id,
                        document_id=document_id,
                        batch_id=batch_id,
                    )
                metrics = _get_metrics()
                if metrics is not None:
                    metrics.record_qdrant_call(success=True, retries=attempt)
                return result
            except Exception as exc:
                last_exc = exc
                if _is_invalid_filter_schema(exc):
                    self._clear_unhealthy()
                    log_event(
                        "INVALID_QDRANT_FILTER_SCHEMA",
                        operation=operation,
                        error=str(exc)[:300],
                        request_id=request_id,
                        document_id=document_id,
                        batch_id=batch_id,
                    )
                    logger.error("INVALID_QDRANT_FILTER_SCHEMA | operation=%s error=%s", operation, str(exc)[:300])
                    metrics = _get_metrics()
                    if metrics is not None:
                        metrics.record_qdrant_call(success=False, retries=attempt)
                    if operation in {"count", "payload_value_exists"}:
                        return 0
                    return []
                transient = _is_transient(exc)
                self._cb.record_failure()
                log_event(
                    "QDRANT_RETRY",
                    operation=operation,
                    attempt=attempt,
                    max_attempts=MAX_ATTEMPTS,
                    transient=transient,
                    error=str(exc)[:300],
                    request_id=request_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    circuit_state=self._cb.state,
                )

                if _is_read_operation(operation):
                    self._mark_unhealthy(exc)
                if transient and _should_reset_client(exc):
                    self._reset_client()
                if _is_ssl_timeout(exc) and attempt >= 1:
                    break
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(_backoff(attempt))
                else:
                    break

        log_event(
            "QDRANT_EXHAUSTED",
            operation=operation,
            attempts=MAX_ATTEMPTS,
            error=str(last_exc)[:300],
            request_id=request_id,
            document_id=document_id,
            batch_id=batch_id,
        )
        metrics = _get_metrics()
        if metrics is not None:
            metrics.record_qdrant_call(success=False, retries=MAX_ATTEMPTS - 1)
        raise last_exc  # type: ignore[misc]

    def ensure_collection(self) -> None:
        global COLLECTION_READY

        def _fn(client: QdrantClient) -> None:
            if not client.collection_exists(QDRANT_COLLECTION):
                client.create_collection(
                    collection_name=QDRANT_COLLECTION,
                    vectors_config=VectorParams(
                        size=QDRANT_VECTOR_SIZE,
                        distance=Distance.COSINE,
                    ),
                )
                self._payload_indexes_ready = False
                log_event("QDRANT_COLLECTION_CREATED", collection=QDRANT_COLLECTION)

        self._call("ensure_collection", _fn)
        COLLECTION_READY = True

    def ensure_payload_indexes(self) -> None:
        if self._payload_indexes_ready:
            return

        with self._payload_index_lock:
            if self._payload_indexes_ready:
                return
            if not COLLECTION_READY:
                raise RuntimeError("Qdrant collection is not initialized.")

            existing_indexes = {}

            def _schema_fn(client: QdrantClient) -> dict[str, Any]:
                collection_info = client.get_collection(QDRANT_COLLECTION)
                return dict(getattr(collection_info, "payload_schema", None) or {})

            try:
                existing_indexes = self._call("get_payload_schema", _schema_fn) or {}
            except Exception:
                existing_indexes = {}

            for field in PAYLOAD_INDEX_FIELDS:
                expected_schema = PAYLOAD_INDEX_SCHEMAS.get(field, PayloadSchemaType.KEYWORD)
                existing_schema = existing_indexes.get(field)
                if existing_schema is not None and _payload_schema_matches(existing_schema, expected_schema):
                    continue

                def _fn(client: QdrantClient, _field=field) -> None:
                    try:
                        if _field in existing_indexes:
                            try:
                                client.delete_payload_index(
                                    collection_name=QDRANT_COLLECTION,
                                    field_name=_field,
                                    wait=True,
                                )
                            except Exception as exc:
                                if "not found" not in str(exc).lower():
                                    raise
                        client.create_payload_index(
                            collection_name=QDRANT_COLLECTION,
                            field_name=_field,
                            field_schema=PAYLOAD_INDEX_SCHEMAS.get(_field, PayloadSchemaType.KEYWORD),
                            wait=True,
                        )
                        log_event(
                            "QDRANT_INDEX_READY",
                            field_name=_field,
                            field_schema=str(PAYLOAD_INDEX_SCHEMAS.get(_field, PayloadSchemaType.KEYWORD)).split(".")[-1],
                        )
                    except Exception as exc:
                        if "already exists" in str(exc).lower() or "conflict" in str(exc).lower():
                            return
                        raise

                self._call("ensure_payload_index", _fn)

            self._payload_indexes_ready = True
            log_event("QDRANT_PAYLOAD_INDEXES_READY", collection=QDRANT_COLLECTION)

    def initialize_collection(self) -> None:
        if self._collection_init_done and COLLECTION_READY and self._payload_indexes_ready:
            return
        with self._collection_init_lock:
            if self._collection_init_done and COLLECTION_READY and self._payload_indexes_ready:
                return
            self.ensure_collection()
            self.ensure_payload_indexes()
            self._collection_init_done = True

    def upsert(
        self,
        points: list[PointStruct],
        *,
        document_id: str = "",
        batch_id: str = "",
        wait: bool = False,
    ) -> None:
        if not points:
            return

        total = len(points)
        done = 0
        batches = [points[index : index + BATCH_SIZE] for index in range(0, total, BATCH_SIZE)]

        for batch_index, batch in enumerate(batches):
            batch_label = f"{batch_id or str(uuid.uuid4())[:8]}:{batch_index + 1}/{len(batches)}"
            _wait_for_query_idle("upsert_batch", batch_id=batch_label, document_id=document_id)

            def _fn(client: QdrantClient, _batch=batch, _wait=bool(wait)) -> None:
                client.upsert(
                    collection_name=QDRANT_COLLECTION,
                    points=_batch,
                    wait=_wait,
                )

            self._call("upsert_batch", _fn, document_id=document_id, batch_id=batch_label)
            done += len(batch)
            log_event(
                "QDRANT_BATCH_UPSERTED",
                document_id=document_id,
                batch=batch_label,
                batch_size=len(batch),
                total_done=done,
                total=total,
            )

    def delete_by_document_id(self, document_id: str) -> None:
        normalized_document_id = str(document_id or "").strip()
        if not normalized_document_id:
            return

        selector = Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=_normalize_indexed_value("document_id", normalized_document_id)))]
        )

        def _fn(client: QdrantClient) -> None:
            client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=selector,
                wait=True,
            )

        self._call("delete_by_document_id", _fn, document_id=normalized_document_id)
        log_event("QDRANT_DELETED", document_id=normalized_document_id)

    def delete_point_ids(self, point_ids: list[str], *, document_id: str = "") -> int:
        normalized_ids = [str(point_id).strip() for point_id in point_ids or [] if str(point_id).strip()]
        if not normalized_ids:
            return 0

        selector = PointIdsList(points=normalized_ids)

        def _fn(client: QdrantClient) -> None:
            client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=selector,
                wait=True,
            )

        self._call("delete_point_ids", _fn, document_id=str(document_id or "").strip())
        log_event(
            "QDRANT_POINTS_DELETED",
            document_id=str(document_id or "").strip(),
            point_count=len(normalized_ids),
        )
        return len(normalized_ids)

    def set_payload(self, point_ids: list[str], payload: dict[str, object], *, document_id: str = "") -> int:
        normalized_ids = [str(point_id).strip() for point_id in point_ids or [] if str(point_id).strip()]
        normalized_payload = {
            str(key): value
            for key, value in dict(payload or {}).items()
            if str(key).strip() and value is not None
        }
        if not normalized_ids or not normalized_payload:
            return 0

        def _fn(client: QdrantClient) -> None:
            client.set_payload(
                collection_name=QDRANT_COLLECTION,
                payload=normalized_payload,
                points=normalized_ids,
                wait=True,
            )

        self._call("set_payload", _fn, document_id=str(document_id or "").strip())
        log_event(
            "QDRANT_PAYLOAD_UPDATED",
            document_id=str(document_id or "").strip(),
            point_count=len(normalized_ids),
            field_count=len(normalized_payload),
        )
        return len(normalized_ids)

    def delete_payload_keys(self, point_ids: list[str], keys: list[str], *, document_id: str = "") -> int:
        normalized_ids = [str(point_id).strip() for point_id in point_ids or [] if str(point_id).strip()]
        normalized_keys = sorted({str(key).strip() for key in keys or [] if str(key).strip()})
        if not normalized_ids or not normalized_keys:
            return 0

        def _fn(client: QdrantClient) -> None:
            client.delete_payload(
                collection_name=QDRANT_COLLECTION,
                keys=normalized_keys,
                points=normalized_ids,
                wait=True,
            )

        self._call("delete_payload", _fn, document_id=str(document_id or "").strip())
        log_event(
            "QDRANT_PAYLOAD_KEYS_DELETED",
            document_id=str(document_id or "").strip(),
            point_count=len(normalized_ids),
            keys=normalized_keys,
        )
        return len(normalized_ids)

    def count(self, document_id: str | None = None) -> int:
        count_filter: Filter | None = None
        if document_id:
            count_filter = Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=_normalize_indexed_value("document_id", document_id)))]
            )

        def _fn(client: QdrantClient) -> int:
            result = client.count(
                collection_name=QDRANT_COLLECTION,
                count_filter=count_filter,
                exact=True,
            )
            return int(result.count if hasattr(result, "count") else result)

        try:
            return self._call("count", _fn, document_id=document_id or "")
        except Exception as exc:
            log_event("QDRANT_COUNT_FAILED", document_id=document_id or "", error=str(exc)[:200])
            return 0

    def payload_value_exists(self, field_name: str, field_value: str, *, document_id: str = "") -> bool:
        normalized_field = str(field_name or "").strip()
        normalized_value = _normalize_indexed_value(normalized_field, field_value)
        if not normalized_field or not normalized_value:
            return False

        count_filter = Filter(
            must=[FieldCondition(key=normalized_field, match=MatchValue(value=normalized_value))]
        )

        def _fn(client: QdrantClient) -> int:
            result = client.count(
                collection_name=QDRANT_COLLECTION,
                count_filter=count_filter,
                exact=True,
            )
            return int(result.count if hasattr(result, "count") else result)

        try:
            return bool(self._call("payload_value_exists", _fn, document_id=document_id or ""))
        except Exception as exc:
            log_event(
                "QDRANT_PAYLOAD_LOOKUP_FAILED",
                document_id=document_id or "",
                field_name=normalized_field,
                error=str(exc)[:200],
            )
            return False

    def scroll(
        self,
        *,
        document_id: str | None = None,
        offset=None,
        limit: int = 1000,
        with_vectors: bool = False,
    ):
        scroll_filter: Filter | None = None
        if document_id:
            scroll_filter = Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=_normalize_indexed_value("document_id", document_id)))]
            )

        def _fn(client: QdrantClient):
            return client.scroll(
                collection_name=QDRANT_COLLECTION,
                scroll_filter=scroll_filter,
                offset=offset,
                limit=limit,
                with_payload=True,
                with_vectors=with_vectors,
            )

        return self._call("scroll", _fn, document_id=document_id or "")

    def retrieve(
        self,
        point_ids: list[str],
        *,
        with_vectors: bool = False,
        document_id: str = "",
    ):
        normalized_ids = [str(point_id).strip() for point_id in point_ids or [] if str(point_id).strip()]
        if not normalized_ids:
            return []

        def _fn(client: QdrantClient):
            return client.retrieve(
                collection_name=QDRANT_COLLECTION,
                ids=normalized_ids,
                with_payload=True,
                with_vectors=with_vectors,
            )

        return self._call("retrieve", _fn, document_id=document_id or "")

    def search(
        self,
        query_vector: list[float],
        *,
        k: int,
        query_filter: Filter | None = None,
        document_id: str = "",
        allow_unfiltered: bool = False,
        payload_fields: list[str] | None = None,
    ):
        if query_filter is None and not allow_unfiltered:
            log_event(
                "QDRANT_SEARCH_NO_FILTER",
                k=k,
                document_id=document_id,
                detail="search called without filter; returning empty to prevent global leakage",
            )
            return []

        def _fn(client: QdrantClient):
            request_kwargs = {
                "collection_name": QDRANT_COLLECTION,
                "query": query_vector,
                "limit": k,
                "with_payload": list(payload_fields) if payload_fields else True,
                "with_vectors": False,
                "search_params": SearchParams(hnsw_ef=QDRANT_SEARCH_HNSW_EF, exact=False),
            }
            if query_filter is not None:
                request_kwargs["query_filter"] = query_filter
            result = client.query_points(**request_kwargs)
            return result.points if hasattr(result, "points") else result

        return self._call(
            "search",
            _fn,
            document_id=document_id,
            allow_unfiltered=allow_unfiltered,
        )

    def verify_document_indexed(
        self,
        document_id: str,
        expected_chunk_ids: list[str],
        *,
        max_attempts: int = 3,
        delay_s: float = 1.0,
    ) -> tuple[bool, int]:
        normalized_document_id = str(document_id or "").strip()
        expected_set = {str(chunk_id) for chunk_id in expected_chunk_ids if chunk_id}
        if not expected_set:
            return True, 0

        found_count = 0
        for attempt in range(max_attempts):
            if attempt > 0:
                time.sleep(delay_s * attempt)
            try:
                points = self.retrieve(
                    sorted(expected_set),
                    document_id=normalized_document_id,
                )
                found_ids = {str(point.id) for point in points if getattr(point, "id", None) is not None}
                found_count = len(found_ids)
                missing = expected_set - found_ids

                log_event(
                    "QDRANT_VERIFY",
                    document_id=normalized_document_id,
                    attempt=attempt,
                    expected=len(expected_set),
                    found=found_count,
                    missing_count=len(missing),
                    lookup_method="retrieve",
                )
                if not missing:
                    return True, found_count
            except Exception as exc:
                log_event(
                    "QDRANT_VERIFY_ERROR",
                    document_id=normalized_document_id,
                    attempt=attempt,
                    error=str(exc)[:200],
                )

        log_event(
            "QDRANT_VERIFY_FAILED",
            document_id=normalized_document_id,
            attempts=max_attempts,
            expected=len(expected_set),
            found=found_count,
        )
        return False, found_count

    def circuit_is_open(self) -> bool:
        return self._cb.is_open

    def circuit_state(self) -> str:
        return self._cb.state

    def circuit_failure_count(self) -> int:
        return self._cb.failure_count

    def collection_ready(self) -> bool:
        return bool(COLLECTION_READY and self._payload_indexes_ready)


_RESILIENCE_INSTANCE: QdrantResilience | None = None
_RESILIENCE_LOCK = threading.Lock()


def get_qdrant_resilience() -> QdrantResilience:
    global _RESILIENCE_INSTANCE
    if _RESILIENCE_INSTANCE is None:
        with _RESILIENCE_LOCK:
            if _RESILIENCE_INSTANCE is None:
                _RESILIENCE_INSTANCE = QdrantResilience()
    return _RESILIENCE_INSTANCE
