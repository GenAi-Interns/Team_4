from types import SimpleNamespace

import pytest

from backend.rag import reranking
from backend.rag.reranking import post_retrieval_rank_entries


def _doc(text: str, *, document_id: str, page: int, chunk_id: str, source_name: str = "Policy"):
    return SimpleNamespace(
        page_content=text,
        metadata={
            "document_id": document_id,
            "page": page,
            "chunk_id": chunk_id,
            "source_name": source_name,
            "source": source_name,
        },
    )


def _entry(document, score: float):
    return {
        "document": document,
        "raw_score": score,
        "combined_relevance": score,
        "hybrid_score": score,
        "similarity": score,
        "score": score,
    }


def _write_required_reranker_files(path):
    path.mkdir(parents=True, exist_ok=True)
    for name in reranking.REQUIRED_LOCAL_RERANKER_FILES:
        (path / name).write_text("{}", encoding="utf-8")


def test_reranking_caps_same_document_chunks_before_selection():
    same_document_entries = [
        _entry(
            _doc(
                f"Leave reimbursement approval policy detail {index}.",
                document_id="doc-primary",
                page=index,
                chunk_id=f"primary-{index}",
            ),
            0.9 - (index * 0.01),
        )
        for index in range(4)
    ]
    secondary = _entry(
        _doc(
            "Expense reimbursement claims require manager approval.",
            document_id="doc-secondary",
            page=0,
            chunk_id="secondary-1",
            source_name="Expense Reimbursement Policy",
        ),
        0.84,
    )

    class FakeModel:
        def predict(self, pairs, **_kwargs):
            return [0.6 + (index * 0.01) for index, _pair in enumerate(pairs)]

    ranked = post_retrieval_rank_entries(
        "Explain leave carry forward reimbursement rules",
        [*same_document_entries, secondary],
        model=FakeModel(),
    )
    primary_count = sum(1 for entry in ranked if entry["document"].metadata["document_id"] == "doc-primary")

    assert primary_count <= 2
    assert any(entry["document"].metadata["document_id"] == "doc-secondary" for entry in ranked)


def test_candidate_reranker_loads_local_model_path_first(monkeypatch, tmp_path):
    reranking._reset_reranker_state_for_tests()
    local_model_path = tmp_path / "cross-encoder"
    _write_required_reranker_files(local_model_path)
    calls = []

    class FakeCrossEncoder:
        def __init__(self, model_ref, **kwargs):
            calls.append((model_ref, dict(kwargs)))
            self.model_ref = model_ref

    monkeypatch.setattr(reranking.config, "RERANKER_ENABLED", True)
    monkeypatch.setattr(reranking.config, "RERANKER_MODEL_NAME", "cross-encoder/remote")
    monkeypatch.setattr(reranking.config, "RERANKER_LOCAL_MODEL_PATH", str(local_model_path))
    monkeypatch.setattr(reranking.config, "RERANKER_ALLOW_DOWNLOAD", False)
    monkeypatch.setattr(reranking.config, "RERANKER_LOAD_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(reranking, "_cross_encoder_class", lambda: FakeCrossEncoder)

    try:
        candidate_reranker = reranking.CandidateReranker()
        model = candidate_reranker._load_model()

        assert isinstance(model, FakeCrossEncoder)
        assert model is candidate_reranker._load_model()
        assert calls == [(str(local_model_path), {"local_files_only": True})]

        status = reranking.get_reranker_status()
        assert status["status"] == "ready"
        assert status["load_source"] == "local_path"
        assert status["reranker_loaded_local"] is True
        assert status["reranker_loaded_remote"] is False
        assert status["reranker_fallback_active"] is False
    finally:
        reranking._reset_reranker_state_for_tests()


def test_candidate_reranker_raises_when_local_model_missing(monkeypatch, tmp_path):
    reranking._reset_reranker_state_for_tests()
    calls = []

    class MissingCrossEncoder:
        def __init__(self, model_ref, **kwargs):
            calls.append((model_ref, dict(kwargs)))
            raise RuntimeError("offline cache miss")

    monkeypatch.setattr(reranking.config, "RERANKER_ENABLED", True)
    monkeypatch.setattr(reranking.config, "RERANKER_MODEL_NAME", "cross-encoder/missing")
    monkeypatch.setattr(reranking.config, "RERANKER_LOCAL_MODEL_PATH", str(tmp_path / "missing-model"))
    monkeypatch.setattr(reranking.config, "RERANKER_ALLOW_DOWNLOAD", False)
    monkeypatch.setattr(reranking.config, "RERANKER_LOAD_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(reranking, "_cross_encoder_class", lambda: MissingCrossEncoder)

    try:
        first_reranker = reranking.CandidateReranker()

        with pytest.raises(RuntimeError, match="Local reranker model missing"):
            first_reranker._load_model()
        assert calls == []

        status = reranking.get_reranker_status()
        assert status["status"] == "failed"
        assert status["reranker_fallback_active"] is False
        assert status["reranker_loaded_remote"] is False
    finally:
        reranking._reset_reranker_state_for_tests()


def test_candidate_reranker_never_remote_loads(monkeypatch):
    reranking._reset_reranker_state_for_tests()
    calls = []

    class RemoteCrossEncoder:
        def __init__(self, model_ref, **kwargs):
            calls.append((model_ref, dict(kwargs)))
            if kwargs.get("local_files_only"):
                raise RuntimeError("not cached")
            self.model_ref = model_ref

    monkeypatch.setattr(reranking.config, "RERANKER_ENABLED", True)
    monkeypatch.setattr(reranking.config, "RERANKER_MODEL_NAME", "cross-encoder/remote")
    monkeypatch.setattr(reranking.config, "RERANKER_LOCAL_MODEL_PATH", "")
    monkeypatch.setattr(reranking.config, "RERANKER_ALLOW_DOWNLOAD", True)
    monkeypatch.setattr(reranking.config, "RERANKER_LOAD_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(reranking, "_cross_encoder_class", lambda: RemoteCrossEncoder)

    try:
        with pytest.raises(RuntimeError, match="Reranker failed to load"):
            reranking.CandidateReranker()._load_model()

        assert calls == [(str(reranking.LOCAL_RERANKER_MODEL_PATH), {"local_files_only": True})]

        status = reranking.get_reranker_status()
        assert status["reranker_loaded_remote"] is False
        assert status["reranker_fallback_active"] is False
    finally:
        reranking._reset_reranker_state_for_tests()
