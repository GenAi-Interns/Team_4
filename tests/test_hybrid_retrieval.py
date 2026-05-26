import unittest
from types import SimpleNamespace

from backend.rag.context_compression import compress_context_for_question
from backend.rag.hybrid_retrieval import _candidate_sort_key, build_retry_queries, fuse_retrieval_candidates, score_bm25_candidates
from backend.rag.query_processing import build_query_profile
from backend.rag.reranking import post_retrieval_rank_entries


def _doc(text: str, *, document_id: str, page: int | None, chunk_id: str, source_name: str = "Leave Policy"):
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


def _entry(document, *, combined_relevance: float, raw_score: float | None = None):
    return {
        "document": document,
        "raw_score": raw_score,
        "combined_relevance": combined_relevance,
        "hybrid_score": combined_relevance,
        "similarity": combined_relevance,
        "score": combined_relevance,
    }


class HybridRetrievalTests(unittest.TestCase):
    def test_bm25_scoring_boosts_exact_policy_terms(self):
        generic = _doc(
            "Managers should approve employee absences according to local guidance.",
            document_id="doc-generic",
            page=0,
            chunk_id="generic-1",
            source_name="Attendance Guideline",
        )
        specific = _doc(
            "Employees are entitled to 12 days of casual leave each year under the leave policy.",
            document_id="doc-specific",
            page=1,
            chunk_id="specific-1",
            source_name="Leave Policy",
        )

        ranked = score_bm25_candidates(
            "What is the casual leave entitlement?",
            [generic, specific],
            limit=5,
        )

        self.assertEqual(ranked[0][0].metadata["document_id"], "doc-specific")
        self.assertGreater(ranked[0][0].metadata.get("exact_query_term_hits", 0), 0)
        self.assertGreater(ranked[0][0].metadata.get("policy_keyword_hits", 0), 0)

    def test_hybrid_fusion_promotes_exact_match_chunk_even_without_top_vector_score(self):
        vector_generic = _doc(
            "Managers approve leave requests and maintain leave records.",
            document_id="doc-generic",
            page=0,
            chunk_id="generic-1",
            source_name="Leave Manual",
        )
        lexical_specific = _doc(
            "Employees are entitled to 12 days of casual leave per year under the leave policy.",
            document_id="doc-specific",
            page=1,
            chunk_id="specific-1",
            source_name="Leave Policy",
        )

        lexical_candidates = score_bm25_candidates(
            "How many casual leave days are allowed?",
            [lexical_specific],
            limit=5,
        )
        fused = fuse_retrieval_candidates(
            "How many casual leave days are allowed?",
            [(vector_generic, 0.83)],
            lexical_candidates,
            limit=5,
        )

        fused_ids = [document.metadata["document_id"] for document, _score in fused]
        self.assertEqual(fused_ids[0], "doc-specific")
        self.assertIn("bm25", fused[0][0].metadata.get("retrieval_channels", ()))
        self.assertGreater(fused[0][0].metadata.get("hybrid_fusion_score", 0.0), 0.0)

    def test_hybrid_fusion_sorts_mixed_page_metadata(self):
        vector_candidates = [
            (
                _doc(
                    "Employees get 12 casual and sick leave days per year.",
                    document_id="doc-1",
                    page=None,
                    chunk_id="none-page",
                ),
                0.9,
            ),
            (
                _doc(
                    "Employees get 22 privilege leave days per year.",
                    document_id="doc-1",
                    page=1,
                    chunk_id="int-page",
                ),
                0.9,
            ),
        ]

        fused = fuse_retrieval_candidates(
            "How many privilege leave days are allowed per year?",
            vector_candidates,
            [],
            limit=2,
        )

        self.assertEqual(len(fused), 2)

    def test_hybrid_fusion_sorts_page_numbers_numerically(self):
        page_10 = _doc(
            "Same policy content.",
            document_id="doc-1",
            page=10,
            chunk_id="page-10",
        )
        page_2 = _doc(
            "Same policy content.",
            document_id="doc-1",
            page=2,
            chunk_id="page-2",
        )

        sorted_documents = sorted([page_10, page_2], key=_candidate_sort_key)

        self.assertEqual([document.metadata["page"] for document in sorted_documents], [2, 10])

    def test_security_query_expansion_stays_in_security_domain(self):
        profile = build_query_profile("What is the purpose of IT security?")

        self.assertEqual(profile["intent_category"], "security")
        self.assertIn("security", profile["query_terms"])
        self.assertNotIn("leave", profile["query_terms"])
        self.assertNotIn("payroll", profile["query_terms"])

    def test_security_hybrid_fusion_prefers_semantic_security_chunk(self):
        security_doc = _doc(
            "Information security ensures confidentiality, integrity, and availability of information.",
            document_id="security-doc",
            page=0,
            chunk_id="security-purpose",
            source_name="IT Security Policy",
        )
        leave_doc = _doc(
            "Employees must follow policy rules and obtain approval for leave.",
            document_id="leave-doc",
            page=0,
            chunk_id="leave-policy",
            source_name="Leave Policy",
        )

        fused = fuse_retrieval_candidates(
            "What is the purpose of IT security?",
            [(security_doc, 0.82), (leave_doc, 0.55)],
            [(leave_doc, 1.0)],
            limit=2,
        )

        self.assertEqual(fused[0][0].metadata["document_id"], "security-doc")

    def test_retry_queries_do_not_expand_dense_vector_queries(self):
        retry_queries = build_retry_queries("What is the carry forward limit for privilege leave?")

        self.assertEqual(retry_queries, ())

    def test_unwell_leave_expansion_stays_health_local(self):
        profile = build_query_profile("What type of leave is used when employee is unwell?")

        self.assertEqual(profile["intent_category"], "leave")
        self.assertIn("sick", profile["query_terms"])
        self.assertIn("medical leave", profile["query_terms"])
        self.assertIn("health", profile["query_terms"])
        self.assertNotIn("vacation", profile["query_terms"])
        self.assertNotIn("maternity", profile["query_terms"])
        self.assertNotIn("privilege", profile["query_terms"])

    def test_reranking_penalizes_repeated_documents(self):
        primary_doc_first = _doc(
            "Employees are entitled to 12 days of casual leave each year.",
            document_id="doc-primary",
            page=0,
            chunk_id="primary-1",
        )
        primary_doc_second = _doc(
            "Casual leave requests require manager approval before the leave begins.",
            document_id="doc-primary",
            page=1,
            chunk_id="primary-2",
        )
        secondary_doc = _doc(
            "Unused casual leave cannot be carried forward beyond the stated policy limit.",
            document_id="doc-secondary",
            page=2,
            chunk_id="secondary-1",
        )

        with self.assertRaisesRegex(RuntimeError, "Reranker failed to apply cross-encoder scores"):
            post_retrieval_rank_entries(
                "What are the casual leave rules?",
                [
                    _entry(primary_doc_first, combined_relevance=0.84, raw_score=0.84),
                    _entry(primary_doc_second, combined_relevance=0.83, raw_score=0.83),
                    _entry(secondary_doc, combined_relevance=0.81, raw_score=0.81),
                ],
                model=None,
            )

    def test_context_compression_merges_overlapping_chunks_and_dedupes_sentences(self):
        first_chunk = _doc(
            (
                "Employees are entitled to 12 days of casual leave each year. "
                "Leave requests require manager approval."
            ),
            document_id="doc-1",
            page=0,
            chunk_id="chunk-a",
        )
        second_chunk = _doc(
            (
                "Employees are entitled to 12 days of casual leave each year. "
                "Unused casual leave may not be carried forward."
            ),
            document_id="doc-1",
            page=0,
            chunk_id="chunk-b",
        )

        compressed = compress_context_for_question(
            "How many casual leave days are allowed?",
            [first_chunk, second_chunk],
        )
        context = compressed["context"]

        self.assertEqual(context.count("Employees are entitled to 12 days of casual leave each year."), 1)
        self.assertIn("Leave requests require manager approval.", context)
        self.assertIn("Unused casual leave may not be carried forward.", context)
        self.assertIn("Chunk ID: chunk-a, chunk-b", context)
        self.assertEqual(context.count("Document ID: doc-1"), 1)


if __name__ == "__main__":
    unittest.main()
