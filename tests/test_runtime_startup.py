from types import SimpleNamespace

from backend.core import system_runtime
from backend.rag import qdrant_resilience
from backend.services import supabase_storage


def test_supabase_runtime_status_is_non_blocking_without_cache(monkeypatch):
    monkeypatch.setattr(supabase_storage, "POLICYGPT_OFFLINE_MODE", False)
    monkeypatch.setattr(supabase_storage, "SUPABASE_SYNC_ENABLED", True)
    monkeypatch.setattr(supabase_storage, "create_client", object())
    monkeypatch.setattr(supabase_storage, "has_cached_pdf_list", lambda: False)
    monkeypatch.setattr(supabase_storage, "get_cached_pdf_list", lambda: [])
    monkeypatch.setattr(
        supabase_storage,
        "list_pdfs",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("supabase list should stay deferred")),
    )

    status = supabase_storage.supabase_runtime_status(force_refresh=False)

    assert status["status"] == "pending"
    assert status["ready"] is False
    assert status["cache_loaded"] is False


def test_ensure_payload_indexes_skips_existing_schema(monkeypatch):
    resilience = qdrant_resilience.QdrantResilience()
    payload_schema = {
        field: SimpleNamespace(
            data_type=qdrant_resilience.PAYLOAD_INDEX_SCHEMAS.get(
                field,
                qdrant_resilience.PayloadSchemaType.KEYWORD,
            )
        )
        for field in qdrant_resilience.PAYLOAD_INDEX_FIELDS
    }
    operations = []

    def fake_call(operation, _fn, *args, **kwargs):
        del args, kwargs
        operations.append(operation)
        if operation == "get_payload_schema":
            return payload_schema
        raise AssertionError(f"unexpected qdrant call: {operation}")

    monkeypatch.setattr(qdrant_resilience, "COLLECTION_READY", True)
    monkeypatch.setattr(qdrant_resilience, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(resilience, "_call", fake_call)

    resilience.ensure_payload_indexes()

    assert operations == ["get_payload_schema"]
    assert resilience.collection_ready() is True


def test_warm_runtime_dependencies_defers_full_sync(monkeypatch):
    background_calls = []

    class FakeResilience:
        def initialize_collection(self):
            return None

    monkeypatch.setattr(system_runtime, "_STARTUP_COMPLETED", False)
    monkeypatch.setattr(system_runtime, "_MAINTENANCE_STARTED", False)
    monkeypatch.setattr(system_runtime, "_STARTUP_STATUS", {})
    monkeypatch.setattr(system_runtime, "disable_queue_processing", lambda: None)
    monkeypatch.setattr(system_runtime, "ensure_policy_documents_schema", lambda: None)
    monkeypatch.setattr(system_runtime.Base.metadata, "create_all", lambda bind=None, **_kwargs: None)
    monkeypatch.setattr(system_runtime, "refresh_document_runtime_cache", lambda: None)
    monkeypatch.setattr(system_runtime, "get_vector_db", lambda: object())
    monkeypatch.setattr("backend.rag.qdrant_resilience.get_qdrant_resilience", lambda: FakeResilience())
    monkeypatch.setattr("backend.rag.vector_store.get_embeddings", lambda: object())
    monkeypatch.setattr(
        "backend.rag.reranking.get_candidate_reranker",
        lambda: SimpleNamespace(warm_load=lambda: {"model_loaded": True}),
    )
    monkeypatch.setattr(system_runtime, "retry_failed_indexing_documents", lambda **_kwargs: [])
    monkeypatch.setattr(system_runtime, "start_queue_worker", lambda: None)
    monkeypatch.setattr(system_runtime, "enable_queue_processing", lambda: None)
    monkeypatch.setattr(system_runtime, "has_pending_documents", lambda: False)
    monkeypatch.setattr(
        system_runtime,
        "mark_document_sync_scheduled",
        lambda **_kwargs: {"status": "scheduled", "generation_id": 1, "completed": False},
    )
    monkeypatch.setattr(
        system_runtime,
        "start_background_maintenance_jobs",
        lambda **kwargs: background_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(system_runtime, "_publish_runtime_services", lambda status=None: dict(status or {}))
    monkeypatch.setattr(
        system_runtime,
        "validate_system",
        lambda **_kwargs: {
            "database": {"status": "connected"},
            "vector_db": {"status": "connected"},
            "embeddings": {"status": "ready"},
            "supabase": {"status": "pending"},
        },
    )
    monkeypatch.setattr(system_runtime, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        system_runtime,
        "synchronize_document_services",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("startup must not run full sync")),
    )

    result = system_runtime.warm_runtime_dependencies()

    assert background_calls == [
        {"initial_delay_seconds": system_runtime._INITIAL_BACKGROUND_SYNC_DELAY_SECONDS}
    ]
    assert result["db_ready"] is True
    assert result["vector_ready"] is True
    assert result["embedding_ready"] is True
    assert result["queue_worker_ready"] is True
    assert result["app_ready"] is True
    assert result["maintenance_started"] is True
    assert result["sync_ready"] is False
