from contextlib import contextmanager
from types import SimpleNamespace

from langchain_core.documents import Document as LangChainDocument

from backend import pdf_utils
from backend.core import system_sync
from backend.rag import rag_documents
from backend.services.storage_sync_service import resolve_document_urls


def test_resolve_document_urls_prefers_document_route_for_local_files(tmp_path):
    pdf_path = tmp_path / "HR_POLICY.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%local")

    document_record = SimpleNamespace(
        id=42,
        original_filename="HR_POLICY.pdf",
        filename="HR_POLICY.pdf",
        storage_path="policies/HR_POLICY.pdf",
        local_source_path=str(pdf_path),
        url="",
    )

    urls = resolve_document_urls(document_record)

    assert urls["signed_url"] == "/documents/42/file"
    assert urls["preview_url"] == "/documents/42/file"
    assert urls["storage_path"] == "policies/HR_POLICY.pdf"


def test_load_documents_from_storage_uses_registry_loader(monkeypatch):
    ok_document = SimpleNamespace(id=1, filename="HR_POLICY.pdf", storage_backend="local")
    missing_document = SimpleNamespace(id=2, filename="missing.pdf", storage_backend="local")
    loaded_pages = [LangChainDocument(page_content="Policy content", metadata={"document_id": "1"})]

    monkeypatch.setattr(pdf_utils, "list_documents_for_processing", lambda: [ok_document, missing_document])

    def fake_loader(document, *, processing_role=None):
        del processing_role
        if document.id == 1:
            return loaded_pages
        raise FileNotFoundError("missing document")

    monkeypatch.setattr(pdf_utils, "load_document_pages_for_processing", fake_loader)

    documents, loaded_filenames, failed_filenames = pdf_utils.load_documents_from_storage()

    assert documents == loaded_pages
    assert loaded_filenames == {"HR_POLICY.pdf"}
    assert failed_filenames == {"missing.pdf"}


def test_synchronize_local_policy_documents_registers_and_queues(monkeypatch, tmp_path):
    pdf_path = tmp_path / "HR_POLICY.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%local-policy")

    captured_upserts = []
    queued_jobs = []

    class FakeQuery:
        def __init__(self, documents):
            self._documents = list(documents)

        def filter(self, *_args, **_kwargs):
            return self

        def all(self):
            return list(self._documents)

    class FakeSession:
        def __init__(self, documents):
            self._documents = list(documents)

        def query(self, _model):
            return FakeQuery(self._documents)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return False

    @contextmanager
    def fake_named_database_lock(**_kwargs):
        yield

    def fake_upsert_document(**kwargs):
        captured_upserts.append(kwargs)
        return SimpleNamespace(
            id=101,
            filename=kwargs["filename"],
            original_filename=kwargs["original_filename"],
            local_source_path=kwargs["local_source_path"],
            storage_path=kwargs["storage_path"],
            document_hash=kwargs["document_hash"],
            embedding_status=kwargs["embedding_status"],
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

    monkeypatch.setattr(system_sync, "LOCAL_MIGRATION_SOURCE", str(tmp_path))
    monkeypatch.setattr(system_sync, "SessionLocal", lambda: FakeSession([]))
    monkeypatch.setattr(system_sync, "named_database_lock", fake_named_database_lock)
    monkeypatch.setattr(system_sync, "upsert_document", fake_upsert_document)
    monkeypatch.setattr(system_sync, "start_document_reindex_job", fake_start_document_reindex_job)
    monkeypatch.setattr(system_sync, "is_document_job_running", lambda _document_id: False)
    monkeypatch.setattr(system_sync, "refresh_document_runtime_cache", lambda: None)
    monkeypatch.setattr(system_sync, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system_sync, "log_ingestion_trace", lambda **_kwargs: None)

    result = system_sync.synchronize_local_policy_documents(source="test_sync")

    assert result == {"imported_count": 1, "updated_count": 0, "queued_count": 1}
    assert len(captured_upserts) == 1
    assert captured_upserts[0]["storage_backend"] == "local"
    assert captured_upserts[0]["document_type"] == "policy"
    assert captured_upserts[0]["scope"] == "company"
    assert captured_upserts[0]["bucket_type"] == "company"
    assert captured_upserts[0]["document_hash"]
    assert captured_upserts[0]["storage_path"].endswith("HR_POLICY.pdf")
    assert len(queued_jobs) == 1
    assert queued_jobs[0]["document_id"] == 101
    assert queued_jobs[0]["user_id"] == 0
    assert queued_jobs[0]["source"] == "test_sync"
    assert queued_jobs[0]["request_id"]


def test_response_headers_strip_nonserializable_source_objects():
    chunk = LangChainDocument(page_content="Policy content", metadata={"document_id": "1"})

    headers = rag_documents.response_headers(
        {"document_name": "HR_POLICY.pdf", "document_id": "1", "page_number": 2, "highlighted_pdf_path": "", "source_link": "", "highlight_boxes": []},
        [{"document": chunk, "ranking_key": (1.0, 1.0, 0), "source_name": "HR_POLICY.pdf", "page": 2}],
    )

    assert "\"source_name\": \"HR_POLICY.pdf\"" in headers["X-Sources"]
    assert "document" not in headers["X-Sources"]
