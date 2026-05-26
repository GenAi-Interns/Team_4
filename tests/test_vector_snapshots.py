import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.rag import vector_snapshots


def _point(point_id, *, text="", **metadata):
    payload = dict(metadata)
    if text:
        payload["text"] = text
    return SimpleNamespace(id=point_id, payload=payload)


class _CursorClient:
    def __init__(self, responses):
        self._responses = dict(responses)
        self.calls = []

    def scroll(self, **kwargs):
        offset = kwargs.get("offset")
        self.calls.append(dict(kwargs))
        if offset not in self._responses:
            raise AssertionError(f"Unexpected scroll offset: {offset!r}")
        return self._responses[offset]


class VectorSnapshotPaginationTests(unittest.TestCase):
    def setUp(self):
        vector_snapshots.get_vector_documents_snapshot.cache_clear()
        vector_snapshots.get_vector_hierarchy_index.cache_clear()

    def tearDown(self):
        vector_snapshots.get_vector_documents_snapshot.cache_clear()
        vector_snapshots.get_vector_hierarchy_index.cache_clear()

    def test_get_vector_documents_snapshot_follows_qdrant_cursor_offsets(self):
        client = _CursorClient(
            {
                None: (
                    [
                        _point("p1", text="alpha", document_id="doc-1", page=0, source="a.pdf"),
                        _point("p2", text="beta", document_id="doc-2", page=0, source="b.pdf"),
                    ],
                    "cursor-1",
                ),
                "cursor-1": (
                    [
                        _point("p3", text="gamma", document_id="doc-3", page=0, source="c.pdf"),
                    ],
                    None,
                ),
            }
        )

        with (
            patch.object(vector_snapshots, "get_retrieval_vector_db", return_value=client),
            patch.object(vector_snapshots, "vector_collection_count", return_value=3),
            patch.object(vector_snapshots, "annotate_documents", side_effect=lambda documents: documents),
            patch.object(vector_snapshots, "is_active_document_id", return_value=True),
        ):
            snapshot = vector_snapshots.get_vector_documents_snapshot()

        self.assertEqual([call.get("offset") for call in client.calls], [None, "cursor-1"])
        self.assertTrue(all(call.get("with_vectors") is False for call in client.calls))
        self.assertEqual(
            [document.metadata.get("document_id") for document in snapshot],
            ["doc-1", "doc-2", "doc-3"],
        )

    def test_get_vector_hierarchy_index_follows_qdrant_cursor_offsets(self):
        client = _CursorClient(
            {
                None: (
                    [
                        _point("chunk-1", document_id="doc-1", level="paragraph"),
                        _point("section-1", document_id="doc-1", level="section", section_id="s1"),
                    ],
                    "cursor-1",
                ),
                "cursor-1": (
                    [
                        _point("chunk-2", document_id="doc-1", level="paragraph"),
                        _point("chunk-3", document_id="doc-2", level="paragraph"),
                    ],
                    None,
                ),
            }
        )

        with (
            patch.object(vector_snapshots, "get_retrieval_vector_db", return_value=client),
            patch.object(vector_snapshots, "vector_collection_count", return_value=4),
            patch.object(vector_snapshots, "is_active_document_id", return_value=True),
        ):
            hierarchy = vector_snapshots.get_vector_hierarchy_index()

        self.assertEqual([call.get("offset") for call in client.calls], [None, "cursor-1"])
        self.assertEqual(hierarchy["document_chunks"]["doc-1"], ("chunk-1", "chunk-2"))
        self.assertEqual(hierarchy["document_chunks"]["doc-2"], ("chunk-3",))
        self.assertEqual(hierarchy["document_sections"]["doc-1"], ("s1",))


if __name__ == "__main__":
    unittest.main()
