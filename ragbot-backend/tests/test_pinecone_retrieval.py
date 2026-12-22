from dataclasses import replace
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
        match = SimpleNamespace(
            _id="document-id",
            _score=0.8,
            text="Matched passage",
        )
        with patch("ragbot_backend.db.index") as index:
            index.documents.search.return_value = SimpleNamespace(matches=[match])

            passages = _search("question")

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
        self.assertEqual(passages, ["Matched passage"])
        for call in index.documents.search.call_args_list:
            self.assertEqual(call.kwargs["include_fields"], expected_fields)

    def test_search_filters_semantic_results_below_minimum_score(self):
        text_matches = [
            SimpleNamespace(_id="above", text="Above threshold"),
            SimpleNamespace(_id="boundary", text="At threshold"),
            SimpleNamespace(_id="below", text="Below threshold"),
            SimpleNamespace(_id="missing-score", text="Missing score"),
        ]
        semantic_matches = [
            SimpleNamespace(_id="above", _score=0.75, text="Above threshold"),
            SimpleNamespace(_id="boundary", _score=0.6, text="At threshold"),
            SimpleNamespace(_id="below", _score=0.59, text="Below threshold"),
            SimpleNamespace(_id="missing-score", text="Missing score"),
        ]
        with (
            patch(
                "ragbot_backend.services.pinecone_retrieval.settings",
                replace(settings, pinecone_min_semantic_score=0.6),
            ),
            patch("ragbot_backend.db.index") as index,
        ):
            index.documents.search.side_effect = [
                SimpleNamespace(matches=text_matches),
                SimpleNamespace(matches=semantic_matches),
            ]

            passages = _search("question")

        self.assertEqual(passages, ["Above threshold", "At threshold"])


if __name__ == "__main__":
    unittest.main()
