from types import SimpleNamespace

from backend.rag.context_compression import compress_context_for_question
from backend.rag.hybrid_retrieval import fuse_retrieval_candidates, score_bm25_candidates


def _doc(text: str, *, document_id: str, page: int, chunk_id: str, source_name: str):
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


def test_mixed_reimbursement_approval_pipeline_prefers_finance_workflow_docs():
    finance_doc = _doc(
        "Employees submit an expense reimbursement claim for manager approval.",
        document_id="finance",
        page=0,
        chunk_id="finance-1",
        source_name="Expense Reimbursement Policy",
    )
    workflow_doc = _doc(
        "Requests require manager approval before the reimbursement is processed.",
        document_id="workflow",
        page=0,
        chunk_id="workflow-1",
        source_name="Approval Workflow",
    )
    leave_doc = _doc(
        "Employees may request sick leave when they are unwell.",
        document_id="leave",
        page=0,
        chunk_id="leave-1",
        source_name="Leave Policy",
    )

    question = "How do employees request reimbursement approvals?"
    lexical = score_bm25_candidates(question, [finance_doc, workflow_doc, leave_doc], limit=5)
    fused = fuse_retrieval_candidates(question, [(leave_doc, 0.82)], lexical, limit=5)
    fused_ids = [document.metadata["document_id"] for document, _score in fused[:2]]

    assert "finance" in fused_ids
    assert "workflow" in fused_ids


def test_context_build_limits_document_dominance_to_two_chunks():
    documents = [
        _doc(f"Leave policy sentence {index}.", document_id="leave-doc", page=index, chunk_id=f"leave-{index}", source_name="Leave Policy")
        for index in range(4)
    ]
    documents.append(
        _doc(
            "Expense reimbursement requires manager approval.",
            document_id="finance-doc",
            page=0,
            chunk_id="finance-1",
            source_name="Expense Reimbursement Policy",
        )
    )

    compressed = compress_context_for_question("Explain leave carry forward reimbursement rules", documents)
    context = compressed["context"]

    assert context.count("Document ID: leave-doc") <= 2
    assert "Document ID: finance-doc" in context
