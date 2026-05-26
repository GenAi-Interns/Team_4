from types import SimpleNamespace

from backend.core.document_indexing import prepare_uploaded_documents
from backend.rag.filters import effective_owner_id, strict_chunk_scope_allowed, tier_filter_payload
from backend.rag.vector_adapter import normalize_qdrant_payload
from backend.rag import vector_snapshots


def _doc(text: str, **metadata):
    return SimpleNamespace(page_content=text, metadata=dict(metadata))


def _ids(documents):
    return [document.metadata["document_id"] for document in documents]


def test_personal_upload_metadata_uses_canonical_owner_id():
    raw_pages = [_doc("My reimbursement note", page=0)]
    stored_document = {
        "stored_filename": "MyNotes.pdf",
        "original_filename": "MyNotes.pdf",
        "local_path": "",
    }

    prepared = prepare_uploaded_documents(
        raw_pages,
        stored_document,
        "doc-1",
        user_id=42,
        user_role="employee",
        tenant_id="tenant-a",
    )

    metadata = prepared[0].metadata
    assert metadata["scope"] == "personal"
    assert metadata["visibility"] == "private"
    assert metadata["owner_id"] == "42"
    assert metadata["owner_user_id"] == 42
    assert metadata["uploaded_by"] == "42"
    assert metadata["tenant_id"] == "tenant-a"
    assert metadata["document_id"] == "doc-1"


def test_qdrant_payload_keeps_personal_visibility_and_owner_id():
    payload = normalize_qdrant_payload(
        {
            "document_id": "doc-1",
            "tenant_id": "tenant-a",
            "scope": "personal",
            "owner_user_id": "42",
            "source_name": "MyNotes.pdf",
        },
        page_content="Reimbursement is due within five days.",
        default_chunk_index=0,
    )

    assert payload["scope"] == "personal"
    assert payload["visibility"] == "private"
    assert payload["document_type"] == "user_upload"
    assert payload["owner_id"] == "42"
    assert payload["owner_user_id"] == 42


def test_personal_qdrant_filter_is_flat_and_canonical():
    payload = tier_filter_payload("personal", "tenant-a", "42")

    assert payload == {
        "must": [
            {"key": "tenant_id", "match": {"value": "tenant-a"}},
            {"key": "scope", "match": {"value": "personal"}},
            {"key": "owner_user_id", "match": {"value": 42}},
        ],
    }


def test_company_qdrant_filter_requires_company_scope():
    payload = tier_filter_payload("company", "tenant-a", "42")

    assert payload == {
        "must": [
            {"key": "tenant_id", "match": {"value": "tenant-a"}},
            {"key": "scope", "match": {"value": "company"}},
        ],
        "must_not": [{"key": "owner_user_id", "match": {"value": 42}}],
    }


def test_legacy_collection_filter_is_not_tenant_wide():
    payload = tier_filter_payload("collection", "tenant-a", "42")

    assert payload == {
        "must": [
            {"key": "tenant_id", "match": {"value": "tenant-a"}},
            {"key": "scope", "match": {"value": "company"}},
        ]
    }


def test_hybrid_qdrant_filter_allows_company_and_current_user_personal_only():
    payload = tier_filter_payload("hybrid", "tenant-a", "42")

    assert payload == {
        "must": [
            {"key": "tenant_id", "match": {"value": "tenant-a"}},
        ],
        "should": [
            {"key": "scope", "match": {"value": "company"}},
            {
                "must": [
                    {"key": "scope", "match": {"value": "personal"}},
                    {"key": "owner_user_id", "match": {"value": 42}},
                ]
            },
        ],
    }


def test_strict_chunk_validation_blocks_company_personal_leakage():
    personal = {"tenant_id": "tenant-a", "scope": "personal", "owner_id": "42"}
    other_personal = {"tenant_id": "tenant-a", "scope": "personal", "owner_id": "99"}
    company = {"tenant_id": "tenant-a", "scope": "company", "owner_id": "0"}
    malformed = {"tenant_id": "tenant-a", "owner_id": "42"}

    assert strict_chunk_scope_allowed(company, "company", "tenant-a", "42") is True
    assert strict_chunk_scope_allowed(personal, "company", "tenant-a", "42") is False
    assert strict_chunk_scope_allowed(personal, "personal", "tenant-a", "42") is True
    assert strict_chunk_scope_allowed(company, "personal", "tenant-a", "42") is False
    assert strict_chunk_scope_allowed(other_personal, "hybrid", "tenant-a", "42") is False
    assert strict_chunk_scope_allowed(malformed, "hybrid", "tenant-a", "42") is False


def test_personal_snapshot_retrieval_same_user_only(monkeypatch):
    documents = (
        _doc("User 42 reimbursement note", document_id="personal-42", tenant_id="tenant-a", scope="personal", owner_id="42"),
        _doc("User 99 reimbursement note", document_id="personal-99", tenant_id="tenant-a", scope="personal", owner_id="99"),
        _doc("Company reimbursement policy", document_id="company-1", tenant_id="tenant-a", scope="company", owner_id="0"),
    )
    monkeypatch.setattr(vector_snapshots, "get_vector_documents_snapshot", lambda: documents)

    personal_docs = vector_snapshots.accessible_snapshot_documents("tenant-a", "personal", user_id="42")

    assert _ids(personal_docs) == ["personal-42"]


def test_personal_snapshot_retrieval_blocks_other_users(monkeypatch):
    documents = (
        _doc("Private reimbursement note", document_id="personal-42", tenant_id="tenant-a", scope="personal", owner_id="42"),
    )
    monkeypatch.setattr(vector_snapshots, "get_vector_documents_snapshot", lambda: documents)

    personal_docs = vector_snapshots.accessible_snapshot_documents("tenant-a", "personal", user_id="99")

    assert personal_docs == []


def test_hybrid_snapshot_retrieval_includes_company_and_current_user_personal(monkeypatch):
    documents = (
        _doc("User 42 reimbursement note", document_id="personal-42", tenant_id="tenant-a", scope="personal", owner_id="42"),
        _doc("User 99 reimbursement note", document_id="personal-99", tenant_id="tenant-a", scope="personal", owner_id="99"),
        _doc("Company reimbursement policy", document_id="company-1", tenant_id="tenant-a", scope="company", owner_id="0"),
    )
    monkeypatch.setattr(vector_snapshots, "get_vector_documents_snapshot", lambda: documents)

    hybrid_docs = vector_snapshots.accessible_snapshot_documents("tenant-a", "hybrid", user_id="42")

    assert _ids(hybrid_docs) == ["personal-42", "company-1"]


def test_company_snapshot_retrieval_excludes_personal_docs(monkeypatch):
    documents = (
        _doc("User 42 reimbursement note", document_id="personal-42", tenant_id="tenant-a", scope="personal", owner_id="42"),
        _doc("Company reimbursement policy", document_id="company-1", tenant_id="tenant-a", scope="company", owner_id="0"),
    )
    monkeypatch.setattr(vector_snapshots, "get_vector_documents_snapshot", lambda: documents)

    company_docs = vector_snapshots.accessible_snapshot_documents("tenant-a", "company", user_id="42")

    assert _ids(company_docs) == ["company-1"]


def test_legacy_owner_aliases_map_to_effective_owner_for_snapshot(monkeypatch):
    documents = (
        _doc("Legacy owner alias note", document_id="personal-legacy", tenant_id="tenant-a", scope="personal", uploaded_by="42"),
    )
    monkeypatch.setattr(vector_snapshots, "get_vector_documents_snapshot", lambda: documents)

    personal_docs = vector_snapshots.accessible_snapshot_documents("tenant-a", "personal", user_id="42")

    assert effective_owner_id(documents[0].metadata) == "42"
    assert _ids(personal_docs) == ["personal-legacy"]
