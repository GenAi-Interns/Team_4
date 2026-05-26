from types import SimpleNamespace
from unittest.mock import patch

from backend.rag.hybrid_retrieval import fuse_retrieval_candidates, score_bm25_candidates
from backend.rag.query_processing import build_query_profile, classify_query_intents
from backend.rag.rag_retrieval_flow import aggregate_chunks_by_document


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


def _semantic_overlap(question: str, text: str) -> float:
    question_terms = {term for term in question.lower().replace("?", "").split() if len(term) > 3}
    text_terms = {term.strip(".,:;").lower() for term in text.split() if len(term.strip(".,:;")) > 3}
    if not question_terms:
        return 0.0
    return min(1.0, len(question_terms & text_terms) / max(1, len(question_terms)) + 0.45)


def _rank_documents(question: str, documents, vector_candidates=()):
    lexical = score_bm25_candidates(question, documents, limit=12)
    fused = fuse_retrieval_candidates(question, vector_candidates, lexical, limit=12)
    with patch("backend.rag.rag_retrieval_flow.semantic_similarity", side_effect=_semantic_overlap):
        return aggregate_chunks_by_document(fused, question, limit=5)


def _matched_intents(ranked):
    matched = set()
    for document, _score in ranked:
        matched.update(document.metadata.get("matched_intents") or ())
    return matched


def test_multi_intent_document_coverage_finds_reimbursement_leave_and_approval_docs():
    question = "Which indexed policy documents cover reimbursement, leave, and approvals?"
    finance_doc = _doc(
        "Expense reimbursement claims include travel reimbursement, allowance rules, and manager approval.",
        document_id="finance",
        page=0,
        chunk_id="finance-1",
        source_name="Expense_Reimbursement_Policy.pdf",
    )
    leave_doc = _doc(
        "Casual leave and sick leave requests require manager approval before leave is taken.",
        document_id="leave",
        page=0,
        chunk_id="leave-1",
        source_name="Leave_Policy.pdf",
    )
    workflow_doc = _doc(
        "The approval workflow routes policy requests for prior approval and manager approval.",
        document_id="workflow",
        page=0,
        chunk_id="workflow-1",
        source_name="Approval_Workflow_Policy.pdf",
    )
    duplicate_leave = _doc(
        "Leave requests and leave balances are maintained by HR.",
        document_id="leave",
        page=1,
        chunk_id="leave-2",
        source_name="Leave_Policy.pdf",
    )

    ranked = _rank_documents(
        question,
        [finance_doc, leave_doc, workflow_doc, duplicate_leave],
        vector_candidates=[(duplicate_leave, 0.97), (leave_doc, 0.96), (leave_doc, 0.95)],
    )
    ranked_ids = {document.metadata["document_id"] for document, _score in ranked}

    assert "finance" in ranked_ids
    assert "leave" in ranked_ids
    assert "workflow" in ranked_ids
    assert {"reimbursement", "leave", "approval"} <= _matched_intents(ranked)
    assert sum(1 for document, _score in ranked if document.metadata["document_id"] == "leave") <= 2


def test_travel_claims_and_manager_approvals_retrieve_finance_and_workflow():
    question = "Which policies discuss travel claims and manager approvals?"
    finance_doc = _doc(
        "Travel claims are submitted as expense reimbursement claims with receipts.",
        document_id="finance",
        page=0,
        chunk_id="finance-1",
        source_name="Travel_Claims_Policy.pdf",
    )
    workflow_doc = _doc(
        "Manager approvals are required in the approval workflow before claims are processed.",
        document_id="workflow",
        page=0,
        chunk_id="workflow-1",
        source_name="Approval_Workflow_Policy.pdf",
    )
    leave_doc = _doc(
        "Sick leave can be requested when an employee is unwell.",
        document_id="leave",
        page=0,
        chunk_id="leave-1",
        source_name="Leave_Policy.pdf",
    )

    ranked_ids = {document.metadata["document_id"] for document, _score in _rank_documents(question, [finance_doc, workflow_doc, leave_doc])}

    assert "finance" in ranked_ids
    assert "workflow" in ranked_ids


def test_hr_sick_leave_approval_workflow_retrieves_leave_and_workflow():
    question = "Which HR documents contain sick leave approval workflow?"
    leave_doc = _doc(
        "Sick leave requests are HR leave requests and require manager approval.",
        document_id="leave",
        page=0,
        chunk_id="leave-1",
        source_name="Leave_Policy.pdf",
    )
    workflow_doc = _doc(
        "The approval workflow describes request routing for manager approval.",
        document_id="workflow",
        page=0,
        chunk_id="workflow-1",
        source_name="Approval_Workflow_Policy.pdf",
    )
    finance_doc = _doc(
        "Expense reimbursement claims require receipts.",
        document_id="finance",
        page=0,
        chunk_id="finance-1",
        source_name="Expense_Reimbursement_Policy.pdf",
    )

    ranked = _rank_documents(question, [leave_doc, workflow_doc, finance_doc])
    ranked_ids = {document.metadata["document_id"] for document, _score in ranked}

    assert "leave" in ranked_ids
    assert "workflow" in ranked_ids
    assert {"leave", "approval"} <= _matched_intents(ranked)


def test_finance_reimbursement_approvals_retrieve_finance_policy():
    question = "Which finance policies mention reimbursement approvals?"
    finance_doc = _doc(
        "Finance policy requires approval for expense reimbursement and travel reimbursement claims.",
        document_id="finance",
        page=0,
        chunk_id="finance-1",
        source_name="Expense_Reimbursement_Policy.pdf",
    )
    leave_doc = _doc(
        "Leave approval is handled by managers.",
        document_id="leave",
        page=0,
        chunk_id="leave-1",
        source_name="Leave_Policy.pdf",
    )

    ranked = _rank_documents(question, [finance_doc, leave_doc])

    assert ranked[0][0].metadata["document_id"] == "finance"
    assert {"reimbursement", "approval"} <= set(ranked[0][0].metadata.get("matched_intents") or ())


def test_query_profile_freezes_intent_once_and_keeps_embedding_query_clean():
    question = "Which indexed policy documents cover reimbursement, leave, and approvals?"
    build_query_profile.cache_clear()
    with patch("backend.rag.query_processing.classify_query_intents", wraps=classify_query_intents) as classifier:
        profile = build_query_profile(question)

    assert classifier.call_count == 1
    assert profile["vector_query"] == question
    assert profile["embedding_query"] == question
    assert "Relevant policy terms" not in profile["vector_query"]
    assert profile["intent_state"].primary_intent == "reimbursement"
    assert "leave" in profile["intent_state"].secondary_intents
    assert "approval" in profile["intent_state"].secondary_intents
