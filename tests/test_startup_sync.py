from contextlib import contextmanager
from types import SimpleNamespace

from backend.core import system_sync
from backend.services.document_status import DOCUMENT_STATUS_ACTIVE, DOCUMENT_STATUS_INDEXING


class FakeQuery:
    def __init__(self, documents):
        self._documents = list(documents)

    def filter(self, *_args, **_kwargs):
        return self

    def order_by(self, *_args, **_kwargs):
        return self

    def all(self):
        return list(self._documents)


class FakeSession:
    def __init__(self, documents):
        self._documents = list(documents)
        self.deleted = []
        self.committed = False

    def query(self, _model):
        return FakeQuery(self._documents)

    def delete(self, document):
        self.deleted.append(document)

    def commit(self):
        self.committed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        del exc_type, exc, tb
        return False


@contextmanager
def fake_named_database_lock(**_kwargs):
    yield


def test_reconcile_supabase_documents_updates_existing_hash_match_without_requeue(monkeypatch):
    file_bytes = b"%PDF-1.4\nsupabase-policy"
    document_hash = system_sync.compute_checksum(file_bytes)
    existing_document = SimpleNamespace(
        id=7,
        filename="legacy-policy.pdf",
        original_filename="HR_POLICY.pdf",
        url="",
        storage_backend="local_fallback",
        storage_path="legacy-policy.pdf",
        local_source_path="",
        embedding_status=DOCUMENT_STATUS_ACTIVE,
        uploaded_by=None,
        owner_user_id=None,
        document_type="policy",
        scope="company",
        bucket_type="company",
        upload_status="uploaded",
        file_size=len(file_bytes),
        mime_type="application/pdf",
        chunk_count=4,
        embedding_version="model-v1",
        vector_collection=system_sync.VECTOR_COLLECTION_NAME,
        tenant_id="default",
        document_hash=document_hash,
        storage_fingerprint="legacy-fingerprint",
        metadata_version="v8",
    )
    updated_rows = []
    queued_jobs = []

    def fake_update_document_record(document_id, **kwargs):
        updated_rows.append((document_id, kwargs))
        return SimpleNamespace(
            id=document_id,
            filename=kwargs["filename"],
            original_filename=kwargs["original_filename"],
            url=kwargs["url"],
            storage_backend=kwargs["storage_backend"],
            storage_path=kwargs["storage_path"],
            local_source_path=kwargs["local_source_path"],
            embedding_status=kwargs["embedding_status"],
            uploaded_by=kwargs["uploaded_by"],
            owner_user_id=kwargs["owner_user_id"],
            document_type=kwargs["document_type"],
            scope=kwargs["scope"],
            bucket_type=kwargs["bucket_type"],
            upload_status=kwargs["upload_status"],
            file_size=kwargs["file_size"],
            mime_type=kwargs["mime_type"],
            chunk_count=4,
            embedding_version=kwargs["embedding_version"],
            vector_collection=kwargs["vector_collection"],
            tenant_id=kwargs["tenant_id"],
            document_hash=kwargs["document_hash"],
            storage_fingerprint=kwargs["storage_fingerprint"],
            metadata_version=kwargs["metadata_version"],
        )

    def fake_start_document_reindex_job(document_id, *, user_id, request_id=None, source="reindex", force=False):
        del force
        queued_jobs.append(
            {
                "document_id": document_id,
                "user_id": user_id,
                "request_id": request_id,
                "source": source,
            }
        )

    monkeypatch.setattr(system_sync, "refresh_pdf_list_cache", lambda: [{"name": "1712345678901_HR_POLICY.pdf"}])
    monkeypatch.setattr(system_sync, "download_pdf_bytes", lambda _path: file_bytes)
    monkeypatch.setattr(system_sync, "SessionLocal", lambda: FakeSession([existing_document]))
    monkeypatch.setattr(system_sync, "named_database_lock", fake_named_database_lock)
    monkeypatch.setattr(system_sync, "SUPABASE_SYNC_ENABLED", True)
    monkeypatch.setattr(system_sync, "POLICYGPT_OFFLINE_MODE", False)
    monkeypatch.setattr(system_sync, "update_document_record", fake_update_document_record)
    monkeypatch.setattr(system_sync, "upsert_document", lambda **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected insert")))
    monkeypatch.setattr(system_sync, "start_document_reindex_job", fake_start_document_reindex_job)
    monkeypatch.setattr(system_sync, "is_document_job_running", lambda _document_id: False)
    monkeypatch.setattr(system_sync, "refresh_document_runtime_cache", lambda: None)
    monkeypatch.setattr(system_sync, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "log_ingestion_trace", lambda **_kwargs: None)

    result = system_sync._reconcile_supabase_documents(source="test_sync")

    assert result == {
        "supabase_files": 1,
        "imported_count": 0,
        "updated_count": 1,
        "queued_count": 0,
    }
    assert len(updated_rows) == 1
    assert updated_rows[0][0] == 7
    assert updated_rows[0][1]["filename"] == "1712345678901_HR_POLICY.pdf"
    assert updated_rows[0][1]["document_hash"] == document_hash
    assert queued_jobs == []


def test_synchronize_document_services_promotes_existing_vectors_to_active(monkeypatch):
    document = SimpleNamespace(
        id=12,
        filename="HR_POLICY.pdf",
        original_filename="HR_POLICY.pdf",
        url="",
        storage_backend="local",
        storage_path="policies/HR_POLICY.pdf",
        local_source_path="",
        embedding_status=DOCUMENT_STATUS_INDEXING,
        uploaded_by=None,
        owner_user_id=None,
        document_type="policy",
        scope="company",
        bucket_type="company",
        upload_status="uploaded",
        file_size=2048,
        mime_type="application/pdf",
        chunk_count=0,
        embedding_version="model-v1",
        vector_collection=system_sync.VECTOR_COLLECTION_NAME,
        tenant_id="default",
        metadata_version="v9",
        upload_date=None,
    )
    payload = dict(system_sync._canonical_document_payload(document))
    payload["text"] = "Policy text"

    class FakeQdrant:
        def delete_point_ids(self, *_args, **_kwargs):
            raise AssertionError("duplicate cleanup should not run")

        def set_payload(self, *_args, **_kwargs):
            raise AssertionError("payload repair should not run")

        def delete_by_document_id(self, *_args, **_kwargs):
            raise AssertionError("orphan cleanup should not run")

    monkeypatch.setattr(system_sync, "named_database_lock", fake_named_database_lock)
    monkeypatch.setattr(system_sync, "synchronize_local_policy_documents", lambda **_kwargs: {"imported_count": 0, "updated_count": 0, "queued_count": 0})
    monkeypatch.setattr(system_sync, "_reconcile_supabase_documents", lambda **_kwargs: {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0})
    monkeypatch.setattr(system_sync, "_supabase_pdf_names", lambda: set())
    monkeypatch.setattr(system_sync, "_scan_vector_documents", lambda: {
        "documents": {
            "12": {
                "point_ids": ["p1", "p2"],
                "payloads": [payload, payload],
                "duplicate_point_ids": set(),
                "missing_text": False,
                "unique_point_ids": ["p1", "p2"],
                "count": 2,
            }
        },
        "malformed_point_ids": [],
        "scan_ready": True,
    })
    monkeypatch.setattr(system_sync, "SessionLocal", lambda: FakeSession([document]))
    monkeypatch.setattr(system_sync, "_storage_document_present", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(system_sync, "is_document_job_running", lambda _document_id: False)
    monkeypatch.setattr(system_sync, "sync_document_contexts", lambda _contexts: False)
    monkeypatch.setattr(system_sync, "cleanup_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "delete_document_vectors", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "unregister_document_context", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "delete_document_asset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "_invalidate_runtime_state", lambda: None)
    monkeypatch.setattr(system_sync, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("backend.rag.qdrant_resilience.get_qdrant_resilience", lambda: FakeQdrant())

    result = system_sync.synchronize_document_services()

    assert document.embedding_status == DOCUMENT_STATUS_ACTIVE
    assert document.chunk_count == 2
    assert result["mysql_documents"] == 1
    assert result["queued_reindex"] == 0
    assert result["stale_documents_fixed"] == 0


def test_synchronize_document_services_repairs_qdrant_payload_and_duplicates_without_reindex(monkeypatch):
    document = SimpleNamespace(
        id=21,
        filename="HR_POLICY.pdf",
        original_filename="HR_POLICY.pdf",
        url="",
        storage_backend="local",
        storage_path="policies/HR_POLICY.pdf",
        local_source_path="",
        embedding_status=DOCUMENT_STATUS_ACTIVE,
        uploaded_by=None,
        owner_user_id=None,
        document_type="policy",
        scope="company",
        bucket_type="company",
        upload_status="uploaded",
        file_size=2048,
        mime_type="application/pdf",
        chunk_count=1,
        embedding_version="model-v1",
        vector_collection=system_sync.VECTOR_COLLECTION_NAME,
        tenant_id="default",
        metadata_version="v9",
        upload_date=None,
    )
    mismatched_payload = dict(system_sync._canonical_document_payload(document))
    mismatched_payload["source_name"] = "OLD_NAME.pdf"
    mismatched_payload["text"] = "Policy text"
    duplicate_removals = []
    payload_updates = []

    class FakeQdrant:
        def delete_point_ids(self, point_ids, *, document_id=""):
            duplicate_removals.append((tuple(point_ids), document_id))
            return len(point_ids)

        def set_payload(self, point_ids, payload, *, document_id=""):
            payload_updates.append((tuple(point_ids), dict(payload), document_id))
            return len(point_ids)

        def delete_by_document_id(self, *_args, **_kwargs):
            raise AssertionError("orphan cleanup should not run")

    monkeypatch.setattr(system_sync, "named_database_lock", fake_named_database_lock)
    monkeypatch.setattr(system_sync, "synchronize_local_policy_documents", lambda **_kwargs: {"imported_count": 0, "updated_count": 0, "queued_count": 0})
    monkeypatch.setattr(system_sync, "_reconcile_supabase_documents", lambda **_kwargs: {"supabase_files": 0, "imported_count": 0, "updated_count": 0, "queued_count": 0})
    monkeypatch.setattr(system_sync, "_supabase_pdf_names", lambda: set())
    monkeypatch.setattr(system_sync, "_scan_vector_documents", lambda: {
        "documents": {
            "21": {
                "point_ids": ["good-id", "duplicate-id"],
                "payloads": [mismatched_payload, mismatched_payload],
                "duplicate_point_ids": {"duplicate-id"},
                "missing_text": False,
                "unique_point_ids": ["good-id"],
                "count": 1,
            }
        },
        "malformed_point_ids": [],
        "scan_ready": True,
    })
    monkeypatch.setattr(system_sync, "SessionLocal", lambda: FakeSession([document]))
    monkeypatch.setattr(system_sync, "_storage_document_present", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(system_sync, "is_document_job_running", lambda _document_id: False)
    monkeypatch.setattr(system_sync, "sync_document_contexts", lambda _contexts: False)
    monkeypatch.setattr(system_sync, "cleanup_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "delete_document_vectors", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "unregister_document_context", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "delete_document_asset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "_invalidate_runtime_state", lambda: None)
    monkeypatch.setattr(system_sync, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("backend.rag.qdrant_resilience.get_qdrant_resilience", lambda: FakeQdrant())

    result = system_sync.synchronize_document_services()

    assert duplicate_removals == [(("duplicate-id",), "21")]
    assert len(payload_updates) == 1
    assert payload_updates[0][0] == ("good-id",)
    assert payload_updates[0][2] == "21"
    assert result["duplicate_vectors_removed"] == 1
    assert result["queued_reindex"] == 0
    assert result["stale_documents_fixed"] == 1
