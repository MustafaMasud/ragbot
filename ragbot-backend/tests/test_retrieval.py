from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ragbot_backend.services.retrieval import (
    NO_RELEVANT_CONTEXT,
    PDFRetriever,
    TextChunk,
    _rank_chunks,
)


class HybridRankingTests(unittest.TestCase):
    def test_bm25_and_cosine_both_contribute_to_ranking(self):
        chunks = [
            TextChunk("orchid flower facts", page=1),
            TextChunk("flower garden notes", page=2),
            TextChunk("granite geology", page=3),
        ]

        ranked = _rank_chunks(
            query="orchid",
            chunks=chunks,
            query_embedding=[1.0, 0.0],
            chunk_embeddings=[
                [0.8, 0.6],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            limit=3,
        )

        self.assertEqual([chunk.page for chunk, _ in ranked], [1, 2])
        self.assertGreater(ranked[0][1], ranked[1][1])

    def test_cosine_ranks_chunks_when_bm25_has_no_matches(self):
        chunks = [
            TextChunk("flower garden notes", page=1),
            TextChunk("granite geology", page=2),
        ]

        ranked = _rank_chunks(
            query="orchid",
            chunks=chunks,
            query_embedding=[1.0, 0.0],
            chunk_embeddings=[[0.0, 1.0], [1.0, 0.0]],
            limit=2,
        )

        self.assertEqual([chunk.page for chunk, _ in ranked], [2])

    def test_cosine_cutoff_rejects_chunks_even_with_keyword_match(self):
        chunks = [
            TextChunk("orchid flower facts", page=1),
            TextChunk("granite geology", page=2),
        ]

        ranked = _rank_chunks(
            query="orchid",
            chunks=chunks,
            query_embedding=[1.0, 0.0],
            chunk_embeddings=[
                [0.3, (1 - 0.3**2) ** 0.5],
                [0.0, 1.0],
            ],
            limit=2,
        )

        self.assertEqual(ranked, [])


class PDFEmbeddingTests(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_chunks_are_embedded_and_returned_with_page_numbers(self):
        class FakePage:
            def extract_text(self):
                return "The orchid blooms in spring."

        class FakeReader:
            is_encrypted = False
            pages = [FakePage()]

        class FakeClient:
            def __init__(self):
                self.closed = False

            async def embed(self, model, input):
                embeddings = [[1.0, 0.0] for _ in input] if isinstance(input, list) else [[1.0, 0.0]]
                return SimpleNamespace(embeddings=embeddings)

            async def close(self):
                self.closed = True

        indexing_client = FakeClient()
        query_client = FakeClient()
        with (
            patch(
                "ragbot_backend.services.retrieval.PdfReader",
                return_value=FakeReader(),
            ),
            patch(
                "ragbot_backend.services.retrieval.AsyncClient",
                side_effect=[indexing_client, query_client],
            ),
        ):
            retriever = await PDFRetriever.from_pdf(b"pdf bytes")
            result = await retriever.search("orchid")

        self.assertIn("[Page 1;", result)
        self.assertIn("The orchid blooms in spring.", result)
        self.assertTrue(indexing_client.closed)
        self.assertTrue(query_client.closed)

    async def test_unrelated_query_returns_default_context_message(self):
        class FakeClient:
            async def embed(self, model, input):
                return SimpleNamespace(embeddings=[[0.0, 1.0]])

            async def close(self):
                pass

        retriever = PDFRetriever(
            chunks=[TextChunk("The orchid blooms in spring.", page=1)],
            embeddings=[[1.0, 0.0]],
        )
        with patch(
            "ragbot_backend.services.retrieval.AsyncClient",
            return_value=FakeClient(),
        ):
            result = await retriever.search("granite geology")

        self.assertEqual(result, NO_RELEVANT_CONTEXT)


if __name__ == "__main__":
    unittest.main()
