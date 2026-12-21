from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ragbot_backend.services.pinecone_retrieval import (
    PineconePassage,
    _reciprocal_rank_fusion,
    _search,
)
from ragbot_backend.config import settings


class PineconeReciprocalRankFusionTests(unittest.TestCase):
    def test_fuses_matches_using_documents_api_ids(self):
        ranked_passages = _reciprocal_rank_fusion(
            [
                [SimpleNamespace(_id="shared", text="Shared passage")],
                [
                    SimpleNamespace(_id="other", text="Other passage"),
                    SimpleNamespace(_id="shared", text="Shared passage"),
                ],
            ],
            limit=2,
        )

        self.assertEqual(
            ranked_passages,
            ["Shared passage", "Other passage"],
        )

    def test_passage_resolves_filename_from_metadata_priority(self):
        for metadata, expected in (
            (
                {
                    "filename": "  handbook.pdf ",
                    "source": "other.pdf",
                    "title": "Handbook",
                    "name": "other name",
                },
                "handbook.pdf",
            ),
            ({"source": "archive.pdf", "title": "Archive"}, "archive.pdf"),
            ({"title": "Reference", "name": "reference.pdf"}, "Reference"),
            ({"name": "notes.pdf"}, "notes.pdf"),
        ):
            with self.subTest(metadata=metadata):
                passage = PineconePassage("Matched passage", "document-id", metadata)
                self.assertEqual(passage.filename, expected)

    def test_fused_passage_resolves_filename_from_returned_fields(self):
        passage = _reciprocal_rank_fusion(
            [
                [
                    SimpleNamespace(
                        _id="document-id",
                        fields={
                            settings.pinecone_text_field: "Matched passage",
                            "filename": "guide.pdf",
                        },
                    )
                ]
            ],
            limit=1,
        )[0]

        self.assertEqual(passage.filename, "guide.pdf")

    def test_passage_uses_empty_filename_when_metadata_is_missing(self):
        passage = PineconePassage("Matched passage", "document-id")

        self.assertEqual(passage.filename, "")

    def test_search_requests_source_metadata_with_text(self):
        match = SimpleNamespace(_id="document-id", text="Matched passage")
        with patch("ragbot_backend.db.index") as index:
            index.documents.search.return_value = SimpleNamespace(matches=[match])

            _search("question")

        expected_fields = [
            settings.pinecone_text_field,
            "title",
            "source",
            "url",
            "filename",
            "name",
            "page",
            "page_number",
            "chunk",
            "chunk_index",
        ]
        self.assertEqual(index.documents.search.call_count, 2)
        for call in index.documents.search.call_args_list:
            self.assertEqual(call.kwargs["include_fields"], expected_fields)


if __name__ == "__main__":
    unittest.main()
