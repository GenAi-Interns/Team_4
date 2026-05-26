import logging

from .logging_utils import get_request_context, set_request_context
from .normalization import normalize_document_id

logger = logging.getLogger(__name__)
OWNER_METADATA_FIELDS = ("owner_user_id", "owner_id", "uploaded_by", "user_id")


def normalize_id(x) -> str:
    """Normalize any ID to a stripped string for type-safe comparison."""
    return str(x).strip() if x is not None else ""


def normalize_user_id(value) -> int | None:
    try:
        normalized = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return normalized if normalized >= 0 else None


def _normalize_match_value(key: str, value):
    normalized_key = str(key or "").strip()
    if normalized_key == "owner_user_id":
        return normalize_user_id(value)
    if normalized_key == "document_id":
        normalized_document_id = normalize_id(value)
        return int(normalized_document_id) if normalized_document_id.isdigit() else normalized_document_id
    return normalize_id(value)


def _must_condition(key: str, value) -> dict:
    """Build a single Qdrant 'must' condition."""
    return {"key": str(key), "match": {"value": _normalize_match_value(key, value)}}


def _should_condition(*conditions) -> dict | None:
    should_conds = [condition for condition in conditions if condition is not None]
    if not should_conds:
        return None
    if len(should_conds) == 1:
        return should_conds[0]
    return {"should": should_conds}


def effective_owner_id(metadata: dict) -> str:
    """Resolve canonical owner_id with safe legacy aliases for comparisons."""
    for field in OWNER_METADATA_FIELDS:
        normalized = normalize_id((metadata or {}).get(field))
        if normalized:
            return normalized
    return ""


def _chunk_scope(metadata: dict) -> str:
    scope = normalize_id((metadata or {}).get("scope") or "").lower()
    if scope in {"company", "personal"}:
        return scope

    document_type = normalize_id(
        (metadata or {}).get("document_type")
        or (metadata or {}).get("document_scope")
        or ""
    ).lower()
    if document_type in {"policy", "company"}:
        return "company"
    if document_type in {"user_upload", "personal"}:
        return "personal"

    visibility = normalize_id((metadata or {}).get("visibility") or "").lower()
    if visibility == "company":
        return "company"
    if visibility == "private":
        return "personal"
    return ""


def _log_personal_scope_check(
    *,
    query_user: str,
    chunk_owner: str,
    chunk_scope: str,
    matched: bool,
    reason: str = "",
    filter_payload=None,
) -> None:
    logger.debug(
        "[PERSONAL_SCOPE_CHECK] query_user=%s chunk_owner=%s scope=%s matched=%s reason=%s filter_payload=%s",
        query_user,
        chunk_owner,
        chunk_scope,
        matched,
        reason,
        filter_payload,
    )


def log_scope_enforced(scope: str, user_id: str, top_k: int) -> None:
    logger.info(
        "[SCOPE_ENFORCED] scope=%s user=%s top_k=%s",
        str(scope or "").strip().lower(),
        normalize_id(user_id),
        int(top_k or 0),
    )


def _log_scope_violation(scope: str, chunk_scope: str, chunk_owner: str) -> None:
    logger.warning(
        "[SCOPE_VIOLATION_BLOCKED] query_scope=%s chunk_scope=%s owner=%s",
        str(scope or "").strip().lower(),
        chunk_scope,
        chunk_owner,
    )


def strict_chunk_scope_allowed(metadata: dict, scope: str, tenant_id: str = "", user_id: str = "") -> bool:
    """
    Defense-in-depth scope validation before any local scoring/ranking.

    Company mode admits only company chunks. Personal mode admits only the
    current user's personal chunks. Hybrid admits company chunks plus the
    current user's personal chunks. Malformed chunks are rejected.
    """
    metadata = metadata or {}
    requested_scope = normalize_id(scope or "company").lower()
    requested_tenant = normalize_id(tenant_id)
    requested_user = normalize_id(user_id)
    chunk_tenant = normalize_id(metadata.get("tenant_id"))
    chunk_scope = _chunk_scope(metadata)
    chunk_owner = effective_owner_id(metadata)

    if requested_tenant and chunk_tenant and chunk_tenant != requested_tenant:
        _log_scope_violation(requested_scope, chunk_scope, chunk_owner)
        return False

    if not chunk_scope:
        _log_scope_violation(requested_scope, chunk_scope, chunk_owner)
        return False

    if chunk_scope == "personal" and not chunk_owner:
        _log_scope_violation(requested_scope, chunk_scope, chunk_owner)
        return False

    if requested_scope == "company":
        allowed = chunk_scope == "company"
    elif requested_scope in {"personal", "user"}:
        allowed = chunk_scope == "personal" and bool(requested_user) and chunk_owner == requested_user
    elif requested_scope == "hybrid":
        allowed = chunk_scope == "company" or (
            chunk_scope == "personal" and bool(requested_user) and chunk_owner == requested_user
        )
    elif requested_scope == "my-document":
        allowed = chunk_scope == "company" or (
            chunk_scope == "personal" and bool(requested_user) and chunk_owner == requested_user
        )
    else:
        allowed = chunk_scope == "company"

    if not allowed:
        _log_scope_violation(requested_scope, chunk_scope, chunk_owner)
    return allowed


def build_qdrant_filter(*conditions) -> dict | None:
    """
    Build a Qdrant-native filter with 'must' array.
    Filters out None conditions.
    Returns None if no conditions remain.
    """
    must_conds = [c for c in conditions if c is not None]
    if not must_conds:
        return None
    return {"must": must_conds}


def tenant_filter_condition(tenant_id: str) -> dict:
    """Build tenant isolation condition. Raises if no tenant_id."""
    if not tenant_id or not str(tenant_id).strip():
        raise ValueError("tenant_id must be provided for secure filtration")
    return _must_condition("tenant_id", str(tenant_id).strip())


def document_filter_condition(document_id: str) -> dict | None:
    """Build document_id condition, or None if not provided."""
    normalized = normalize_document_id(document_id)
    if not normalized:
        return None
    return _must_condition("document_id", normalized)


def user_filter_conditions(user_id: str) -> list[dict]:
    """Build user ownership conditions on the canonical owner_user_id field."""
    normalized_user_id = normalize_user_id(user_id)
    if normalized_user_id is None:
        return []
    return [_must_condition("owner_user_id", normalized_user_id)]


def tier_filter_payload(tier: str, tenant_id: str, user_id: str = "", document_id: str = "") -> dict | None:
    """
    Build a Qdrant-native filter payload for the given tier.
    Returns a dict with 'must' array ready for Qdrant search.

    CRITICAL RULES:
    - For tier='document' / scope='my-document': document_id MUST be present and non-empty.
      Raises ValueError if document_id is missing — caller must handle this as empty result,
      NEVER as a trigger for a global/unfiltered search.
    - For tier='personal': user_id MUST be present. Enforces the user's private docs.
    - For tier='company': enforces company-visible docs.
    - For tier='hybrid': allows company docs plus the requesting user's private docs.
    - All IDs are normalized to str before filter construction.
    - The filter is always in Qdrant native format: {"must": [...conditions...]}.
    """
    import logging
    _log = logging.getLogger(__name__)

    normalized_tenant = str(tenant_id or "").strip()
    normalized_doc_id = normalize_document_id(document_id)
    normalized_tier = str(tier or "").strip().lower()

    must_conds = []

    # Always require tenant isolation
    if normalized_tenant:
        must_conds.append(_must_condition("tenant_id", normalized_tenant))

    # Document-scoped: enforce document_id STRICTLY — raise if missing
    if normalized_tier == "document":
        if not normalized_doc_id:
            _log.error(
                "[FILTER_BROKEN] tier_filter_payload called with tier='document' but "
                "document_id is empty — raising to prevent tenant-wide retrieval. "
                "tenant_id=%s", normalized_tenant
            )
            raise ValueError(
                "document_id is required for tier='document' — cannot build a safe filter without it"
            )
        must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug(
            "[FILTER_BUILD] tier=document tenant_id=%s document_id=%s",
            normalized_tenant, normalized_doc_id,
        )

    # Personal mode: user's own private documents only.
    # Keep document_type as a compatibility fallback because existing points
    # may not have visibility populated yet.
    elif normalized_tier == "personal":
        normalized_user_id = normalize_user_id(user_id)
        if normalized_user_id is None:
            _log.error(
                "[FILTER_BROKEN] tier='personal' requires user_id — raising to prevent "
                "cross-user leakage. tenant_id=%s", normalized_tenant
            )
            raise ValueError(
                "user_id is required for tier='personal' — cannot isolate personal docs without it"
            )
        must_conds.append(_must_condition("scope", "personal"))
        must_conds.append(_must_condition("owner_user_id", normalized_user_id))
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug(
            "[FILTER_BUILD] tier=personal tenant_id=%s user_id=%s",
            normalized_tenant, normalized_user_id,
        )

    # Company mode: company-visible documents only.
    elif normalized_tier == "company":
        must_conds.append(_must_condition("scope", "company"))
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        must_not_conds = []
        normalized_user_id = normalize_user_id(user_id)
        if normalized_user_id is not None:
            must_not_conds.append(_must_condition("owner_user_id", normalized_user_id))
        _log.debug(
            "[FILTER_BUILD] tier=company tenant_id=%s", normalized_tenant,
        )

    # Hybrid mode: company docs plus the requesting user's private docs.
    elif normalized_tier == "hybrid":
        normalized_user_id = normalize_user_id(user_id)
        hybrid_should = [
            _must_condition("scope", "company")
        ]
        if normalized_user_id is not None:
            hybrid_should.append(
                {
                    "must": [
                        _must_condition("scope", "personal"),
                        _must_condition("owner_user_id", normalized_user_id),
                    ]
                }
            )
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug("[FILTER_BUILD] tier=hybrid tenant_id=%s", normalized_tenant)
        filter_payload = {"must": must_conds, "should": hybrid_should}
        logger.info(
            "[PERSONAL_SCOPE_FILTER] tier=hybrid query_user=%s filter_payload=%s",
            normalized_user_id,
            filter_payload,
        )
        return filter_payload

    # User-scoped: enforce ownership — only return docs uploaded by this user
    elif normalized_tier == "user":
        normalized_user_id = normalize_user_id(user_id)
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        if normalized_user_id is not None:
            must_conds.append(_must_condition("scope", "personal"))
            must_conds.append(_must_condition("owner_user_id", normalized_user_id))
            _log.debug(
                "[FILTER_BUILD] tier=user tenant_id=%s user_id=%s document_id=%s",
                normalized_tenant, normalized_user_id, normalized_doc_id,
            )

    # "company-legacy" or "all": just tenant isolation (+ optional document)
    else:
        # Tenant-only vector search is not a safe default. Legacy collection/all
        # paths now resolve to company-visible chunks only.
        must_conds.append(_must_condition("scope", "company"))
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))

    if not must_conds:
        return None

    filter_payload = {"must": must_conds}
    if normalized_tier == "company" and "must_not_conds" in locals() and must_not_conds:
        filter_payload["must_not"] = must_not_conds
    if normalized_tier in {"personal", "user"}:
        logger.info(
            "[PERSONAL_SCOPE_FILTER] tier=%s query_user=%s filter_payload=%s",
            normalized_tier,
            normalize_id(user_id),
            filter_payload,
        )
    return filter_payload



def tier_matches_chunk(
    chunk,
    tier: str,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
) -> bool:
    """
    Check if a chunk matches the given tier/scope filter.
    Used for in-memory snapshot filtering.
    """
    if tier == "document":
        return matches_chunk_scope(chunk, tenant_id, "my-document", document_id, user_id)

    if tier in {"personal", "user"}:
        return matches_chunk_scope(chunk, tenant_id, "personal", document_id, user_id)

    if tier == "company":
        return matches_chunk_scope(chunk, tenant_id, "company", document_id, user_id)

    if tier == "hybrid":
        return matches_chunk_scope(chunk, tenant_id, "hybrid", document_id, user_id)

    return matches_chunk_scope(chunk, tenant_id, scope, document_id, user_id)


def matches_chunk_scope(
    chunk,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
) -> bool:
    """
    Check if a chunk matches the current request scope.
    Handles new modes: personal, company, hybrid, plus legacy all/my-document.

    ISOLATION RULES:
    - personal: chunk must have visibility=private AND uploaded_by == user_id
    - company:  chunk must have visibility=company
    - hybrid:   personal chunks only visible to owner; company chunks visible to all
    - my-document: strict document_id match
    - all: tenant only + ownership check for user_upload chunks
    """
    metadata = getattr(chunk, "metadata", {}) or {}
    request_context = get_request_context()
    validation_cache = request_context.get("scope_validation_cache")
    if not isinstance(validation_cache, dict):
        validation_cache = {}
        set_request_context(scope_validation_cache=validation_cache)
    chunk_cache_id = str(
        metadata.get("chunk_id")
        or metadata.get("section_id")
        or metadata.get("id")
        or f"{metadata.get('document_id')}:{metadata.get('page')}:{metadata.get('chunk_index')}"
    ).strip()
    cache_key = "|".join(
        [
            normalize_id(scope).lower(),
            normalize_id(tenant_id),
            normalize_id(user_id),
            normalize_id(document_id),
            chunk_cache_id,
        ]
    )
    if chunk_cache_id and cache_key in validation_cache:
        return bool(validation_cache[cache_key])

    def remember(value: bool) -> bool:
        if chunk_cache_id:
            validation_cache[cache_key] = bool(value)
        return bool(value)

    if scope in {"company", "personal", "hybrid"} and not strict_chunk_scope_allowed(metadata, scope, tenant_id, user_id):
        return remember(False)

    # Always enforce tenant isolation
    chunk_tenant_id = normalize_id(metadata.get("tenant_id"))
    requested_tenant = normalize_id(tenant_id)
    if requested_tenant and chunk_tenant_id and chunk_tenant_id != requested_tenant:
        return remember(False)

    # Optional document_id filter (strict)
    requested_document_id = normalize_id(document_id)
    chunk_document_id = normalize_id(metadata.get("document_id"))
    if requested_document_id and chunk_document_id != requested_document_id:
        return remember(False)

    chunk_raw_visibility = normalize_id(metadata.get("visibility") or "").lower()
    chunk_scope = _chunk_scope(metadata)
    chunk_doc_type = normalize_id(metadata.get("document_type") or metadata.get("document_scope") or "")
    # Derive effective visibility: prefer explicit visibility field, fall back on document_type
    if chunk_raw_visibility in ("private", "company"):
        chunk_visibility = chunk_raw_visibility
    elif chunk_scope == "company" or chunk_doc_type == "policy":
        chunk_visibility = "company"
    elif chunk_scope == "personal" or chunk_doc_type == "user_upload":
        chunk_visibility = "private"
    else:
        chunk_visibility = ""  # unknown / legacy

    chunk_uploaded_by = effective_owner_id(metadata)
    requested_user_id = normalize_id(user_id)

    # ── Personal mode ─────────────────────────────────────────────────────────
    if scope == "personal":
        if chunk_scope != "personal" and chunk_visibility != "private":
            _log_personal_scope_check(
                query_user=requested_user_id,
                chunk_owner=chunk_uploaded_by,
                chunk_scope=chunk_scope,
                matched=False,
                reason="not_personal_scope",
            )
            return remember(False)
        if not requested_user_id:
            _log_personal_scope_check(
                query_user=requested_user_id,
                chunk_owner=chunk_uploaded_by,
                chunk_scope=chunk_scope,
                matched=False,
                reason="missing_query_user",
            )
            return remember(False)
        matched = chunk_uploaded_by == requested_user_id
        _log_personal_scope_check(
            query_user=requested_user_id,
            chunk_owner=chunk_uploaded_by,
            chunk_scope=chunk_scope,
            matched=matched,
            reason="" if matched else "owner_mismatch",
        )
        return remember(matched)

    # ── Company mode ──────────────────────────────────────────────────────────
    if scope == "company":
        return remember(chunk_scope == "company" or chunk_visibility == "company")

    # ── Hybrid mode ───────────────────────────────────────────────────────────
    if scope == "hybrid":
        if chunk_scope == "company" or chunk_visibility == "company":
            return remember(True)
        if chunk_scope == "personal" or chunk_visibility == "private":
            matched = bool(requested_user_id and chunk_uploaded_by == requested_user_id)
            _log_personal_scope_check(
                query_user=requested_user_id,
                chunk_owner=chunk_uploaded_by,
                chunk_scope=chunk_scope,
                matched=matched,
                reason="" if matched else "owner_mismatch",
            )
            return remember(matched)
        return remember(False)

    # ── Legacy: my-document, all, company (old), user_upload isolation ────────
    chunk_doc_scope = _chunk_scope(metadata)
    if chunk_doc_scope == "personal":
        if requested_user_id:
            if chunk_uploaded_by and chunk_uploaded_by != requested_user_id:
                return remember(False)

    return remember(True)
