from __future__ import annotations

import logging
import os
import sys
import threading
import time
from importlib import metadata
from typing import Any

from backend.config import (
    ALLOW_REMOTE_MODEL_DOWNLOADS,
    MIN_SUPPORTED_PYTHON,
    POLICYGPT_OFFLINE_MODE,
    RECOMMENDED_PYTHON_SERIES,
    SUPABASE_BUCKET,
    SUPABASE_SYNC_ENABLED,
    SUPABASE_URL,
    UNSUPPORTED_PYTHON_MIN,
    config as rag_config,
)

logger = logging.getLogger(__name__)

_REPORT_LOCK = threading.RLock()
_STARTUP_REPORT: dict[str, Any] = {
    "generated_at": None,
    "python": {},
    "environment": {},
    "dependencies": {},
    "services": {},
    "warnings": [],
}

CRITICAL_DEPENDENCIES = (
    {
        "package": "fastapi",
        "distribution_names": ("fastapi",),
        "required": True,
        "recommended_version": "0.135.1",
        "replacement": "Keep pinned",
    },
    {
        "package": "pydantic",
        "distribution_names": ("pydantic",),
        "required": True,
        "recommended_version": "2.12.5",
        "replacement": "Keep v2-only path",
    },
    {
        "package": "uvicorn",
        "distribution_names": ("uvicorn",),
        "required": True,
        "recommended_version": "0.42.0",
        "replacement": "Keep pinned",
    },
    {
        "package": "watchfiles",
        "distribution_names": ("watchfiles",),
        "required": False,
        "recommended_version": "1.1.1",
        "replacement": "Pin via uvicorn standard runtime",
    },
    {
        "package": "langchain-core",
        "distribution_names": ("langchain-core",),
        "required": True,
        "recommended_version": "1.4.0",
        "replacement": "Keep pinned",
    },
    {
        "package": "langchain-community",
        "distribution_names": ("langchain-community",),
        "required": True,
        "recommended_version": "0.4.1",
        "replacement": "Keep pinned",
    },
    {
        "package": "langchain-classic",
        "distribution_names": ("langchain-classic",),
        "required": False,
        "recommended_version": "",
        "replacement": "Remove as a direct dependency; tolerate only as transitive",
    },
    {
        "package": "langchain-huggingface",
        "distribution_names": ("langchain-huggingface",),
        "required": True,
        "recommended_version": "1.2.2",
        "replacement": "Keep pinned",
    },
    {
        "package": "sentence-transformers",
        "distribution_names": ("sentence-transformers",),
        "required": True,
        "recommended_version": "5.3.0",
        "replacement": "Keep pinned",
    },
    {
        "package": "transformers",
        "distribution_names": ("transformers",),
        "required": True,
        "recommended_version": "5.8.0",
        "replacement": "Keep pinned",
    },
    {
        "package": "torch",
        "distribution_names": ("torch",),
        "required": True,
        "recommended_version": "2.11.0",
        "replacement": "Keep pinned",
    },
    {
        "package": "qdrant-client",
        "distribution_names": ("qdrant-client",),
        "required": True,
        "recommended_version": "1.17.1",
        "replacement": "Keep pinned",
    },
    {
        "package": "sqlalchemy",
        "distribution_names": ("sqlalchemy", "SQLAlchemy"),
        "required": True,
        "recommended_version": "2.0.48",
        "replacement": "Keep pinned",
    },
    {
        "package": "supabase",
        "distribution_names": ("supabase", "supabase-py"),
        "required": False,
        "recommended_version": "2.28.3",
        "replacement": "Optional cloud sync dependency; local fallback remains supported",
    },
)


def _installed_distribution(*names: str):
    for name in names:
        try:
            return metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def evaluate_python_runtime() -> dict[str, Any]:
    version_tuple = sys.version_info[:3]
    status = "recommended"
    severity = "info"
    detail = f"Python {version_tuple[0]}.{version_tuple[1]}.{version_tuple[2]}"

    if version_tuple[:2] >= UNSUPPORTED_PYTHON_MIN:
        status = "unsupported"
        severity = "error"
        detail = (
            f"{detail} is outside the supported runtime target. "
            f"Use Python {RECOMMENDED_PYTHON_SERIES}.x for PolicyGPT."
        )
    elif version_tuple[:2] != tuple(int(part) for part in RECOMMENDED_PYTHON_SERIES.split(".")):
        status = "supported_with_warning"
        severity = "warning"
        detail = (
            f"{detail} is usable, but PolicyGPT is hardened for Python {RECOMMENDED_PYTHON_SERIES}.x."
        )

    return {
        "status": status,
        "severity": severity,
        "current_version": f"{version_tuple[0]}.{version_tuple[1]}.{version_tuple[2]}",
        "recommended_version": f"{RECOMMENDED_PYTHON_SERIES}.x",
        "minimum_supported_version": ".".join(str(part) for part in MIN_SUPPORTED_PYTHON),
        "detail": detail,
    }


def evaluate_environment() -> dict[str, Any]:
    warnings: list[str] = []
    errors: list[str] = []

    database_configured = bool(
        str(os.getenv("DATABASE_URL") or "").strip()
        or all(
            str(os.getenv(name) or "").strip()
            for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
        )
    )
    if not database_configured:
        errors.append(
            "Database configuration is incomplete. Set DATABASE_URL or DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD."
        )

    if not str(os.getenv("QDRANT_URL") or "").strip():
        errors.append("QDRANT_URL is required for vector retrieval.")

    auth_secret = str(os.getenv("AUTH_SECRET_KEY") or "").strip()
    if not auth_secret:
        warnings.append(
            "AUTH_SECRET_KEY is missing. The application will fall back to its default development secret."
        )

    llm_api_key_configured = bool(
        str(
            rag_config.GROQ_API_KEY
            or rag_config.GROK_API_KEY
            or rag_config.OPENAI_API_KEY
            or rag_config.OPENROUTER_API_KEY
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or ""
        ).strip()
    )
    if not llm_api_key_configured:
        warnings.append("No LLM API key is configured. Answer generation routes will remain unavailable.")

    if POLICYGPT_OFFLINE_MODE:
        warnings.append("Offline mode is enabled. Cloud sync and remote model downloads are disabled.")
    elif not SUPABASE_SYNC_ENABLED:
        warnings.append(
            "Supabase sync is not configured. Local document-only mode remains available and uploads will fall back to local storage."
        )

    if not ALLOW_REMOTE_MODEL_DOWNLOADS:
        warnings.append("Remote model downloads are disabled. Required embedding models must already exist locally.")

    return {
        "status": "error" if errors else ("warning" if warnings else "ok"),
        "offline_mode": POLICYGPT_OFFLINE_MODE,
        "supabase_sync_enabled": SUPABASE_SYNC_ENABLED,
        "allow_remote_model_downloads": ALLOW_REMOTE_MODEL_DOWNLOADS,
        "supabase_bucket": SUPABASE_BUCKET,
        "supabase_url_configured": bool(SUPABASE_URL),
        "errors": errors,
        "warnings": warnings,
    }


def evaluate_dependencies() -> dict[str, Any]:
    entries = []
    warnings: list[str] = []
    errors: list[str] = []

    for spec in CRITICAL_DEPENDENCIES:
        distribution = _installed_distribution(*spec["distribution_names"])
        installed = distribution is not None
        version = distribution.version if distribution is not None else None
        requires_python = distribution.metadata.get("Requires-Python") if distribution is not None else None
        status = "ok"
        risk = "low"

        if not installed:
            if spec["required"]:
                status = "missing"
                risk = "high"
                errors.append(f"{spec['package']} is not installed.")
            else:
                status = "optional_missing"
                risk = "medium" if spec["package"] == "supabase" and not POLICYGPT_OFFLINE_MODE else "low"
        elif spec["package"] == "langchain-classic":
            status = "legacy_present"
            risk = "high"
            warnings.append(
                "langchain-classic is still present in the environment. Keep it out of direct requirements and remove it once langchain-community no longer pulls it transitively."
            )
        elif spec["package"] == "watchfiles" and evaluate_python_runtime()["status"] == "unsupported":
            status = "reload_risk"
            risk = "high"
            warnings.append(
                "watchfiles is installed under Python 3.14+, which is a known reload instability zone for this project."
            )

        entries.append(
            {
                "package": spec["package"],
                "installed": installed,
                "version": version,
                "requires_python": requires_python,
                "status": status,
                "risk": risk,
                "recommended_version": spec["recommended_version"],
                "replacement": spec["replacement"],
            }
        )

    return {
        "status": "error" if errors else ("warning" if warnings else "ok"),
        "packages": entries,
        "warnings": warnings,
        "errors": errors,
    }


def build_startup_report() -> dict[str, Any]:
    python_report = evaluate_python_runtime()
    environment_report = evaluate_environment()
    dependency_report = evaluate_dependencies()

    warnings = list(environment_report["warnings"]) + list(dependency_report["warnings"])
    if python_report["severity"] in {"warning", "error"}:
        warnings.insert(0, python_report["detail"])

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": python_report,
        "environment": environment_report,
        "dependencies": dependency_report,
        "services": {
            "database": {"status": "pending"},
            "vector_db": {"status": "pending"},
            "embeddings": {"status": "pending"},
            "reranker": {
                "status": "pending",
                "model": rag_config.RERANKER_MODEL_NAME,
                "model_name": rag_config.RERANKER_MODEL_NAME,
                "local_model_path": rag_config.RERANKER_LOCAL_MODEL_PATH,
                "allow_remote_downloads": bool(rag_config.RERANKER_ALLOW_DOWNLOAD),
                "load_timeout_seconds": float(rag_config.RERANKER_LOAD_TIMEOUT_SECONDS),
                "reranker_loaded_local": False,
                "reranker_loaded_remote": False,
                "reranker_fallback_active": False,
                "reranker_load_failure_reason": "",
            },
            "queue": {"status": "pending"},
            "application": {"status": "starting"},
            "infrastructure": {
                "status": "pending",
                "mysql_ready": False,
                "qdrant_ready": False,
                "supabase_ready": False,
                "embedding_ready": False,
                "sync_ready": False,
            },
            "document_sync": {"status": "pending"},
            "supabase": {
                "status": "disabled" if POLICYGPT_OFFLINE_MODE else ("configured" if SUPABASE_SYNC_ENABLED else "local_only"),
                "bucket": SUPABASE_BUCKET,
            },
        },
        "warnings": warnings,
    }
    return report


def set_startup_report(report: dict[str, Any]) -> dict[str, Any]:
    with _REPORT_LOCK:
        _STARTUP_REPORT.clear()
        _STARTUP_REPORT.update(report)
        return get_startup_report()


def update_startup_services(services: dict[str, Any]) -> dict[str, Any]:
    with _REPORT_LOCK:
        current_services = dict(_STARTUP_REPORT.get("services") or {})
        current_services.update(services or {})
        _STARTUP_REPORT["services"] = current_services
        return get_startup_report()


def add_runtime_warning(message: str) -> dict[str, Any]:
    warning_text = str(message or "").strip()
    if not warning_text:
        return get_startup_report()

    with _REPORT_LOCK:
        warnings = list(_STARTUP_REPORT.get("warnings") or [])
        if warning_text not in warnings:
            warnings.append(warning_text)
        _STARTUP_REPORT["warnings"] = warnings
        return get_startup_report()


def get_startup_report() -> dict[str, Any]:
    with _REPORT_LOCK:
        return {
            "generated_at": _STARTUP_REPORT.get("generated_at"),
            "python": dict(_STARTUP_REPORT.get("python") or {}),
            "environment": dict(_STARTUP_REPORT.get("environment") or {}),
            "dependencies": dict(_STARTUP_REPORT.get("dependencies") or {}),
            "services": dict(_STARTUP_REPORT.get("services") or {}),
            "warnings": list(_STARTUP_REPORT.get("warnings") or []),
        }


def log_startup_report(report: dict[str, Any]) -> None:
    logger.info(
        "startup_diagnostics | python=%s env=%s deps=%s warnings=%s",
        (report.get("python") or {}).get("status"),
        (report.get("environment") or {}).get("status"),
        (report.get("dependencies") or {}).get("status"),
        len(report.get("warnings") or []),
    )
