import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from ragbot_backend import app
from ragbot_backend.services.pinecone_retrieval import (
    NO_PINECONE_CONTEXT,
    PineconePassage,
)
from ragbot_backend.services.retrieval import NO_RELEVANT_CONTEXT


def _events(response):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]


def _citation_payload(response):
    events = _events(response)
    return next(event["citations"] for event in events if "citations" in event)


class ChatThreadTests(unittest.TestCase):
    def test_supplied_thread_id_is_used_for_each_request(self):
        thread_id = str(uuid4())
        configs = []

        class FakeAgent:
            async def astream(self, messages, config, stream_mode, version):
                configs.append(config)
                if False:
                    yield None

        with patch("ragbot_backend.create_agent", return_value=FakeAgent()):
            with TestClient(app) as client:
                for prompt in ("First question", "Follow-up question"):
                    response = client.post(
                        "/chat/agent",
                        data={"prompt": prompt, "thread_id": thread_id},
                    )
                    self.assertEqual(response.status_code, 200)

        self.assertEqual(
            [config["configurable"]["thread_id"] for config in configs],
            [thread_id, thread_id],
        )

    def test_pdf_is_reembedded_only_when_content_changes(self):
        first_thread_id = str(uuid4())
        second_thread_id = str(uuid4())
        third_thread_id = str(uuid4())

        class FakeAgent:
            async def astream(self, messages, config, stream_mode, version):
                if False:
                    yield None

        with (
            patch("ragbot_backend.create_agent", return_value=FakeAgent()),
            patch(
                "ragbot_backend.PDFRetriever.from_pdf",
                new_callable=AsyncMock,
            ) as index_pdf,
            TestClient(app) as client,
        ):
            for thread_id, content in (
                (first_thread_id, b"same PDF"),
                (first_thread_id, b"same PDF"),
                (second_thread_id, b"same PDF"),
                (third_thread_id, b"updated PDF"),
            ):
                response = client.post(
                    "/chat/agent",
                    data={"prompt": "Question", "thread_id": thread_id},
                    files={"file": ("document.pdf", content, "application/pdf")},
                )
                self.assertEqual(response.status_code, 200)

        self.assertEqual(index_pdf.await_count, 2)

    def test_thread_cannot_switch_to_a_different_pdf(self):
        thread_id = str(uuid4())

        class FakeAgent:
            async def astream(self, messages, config, stream_mode, version):
                if False:
                    yield None

        with (
            patch("ragbot_backend.create_agent", return_value=FakeAgent()),
            patch(
                "ragbot_backend.PDFRetriever.from_pdf",
                new_callable=AsyncMock,
            ) as index_pdf,
            TestClient(app) as client,
        ):
            first_response = client.post(
                "/chat/agent",
                data={"prompt": "Question", "thread_id": thread_id},
                files={"file": ("first.pdf", b"first unique PDF", "application/pdf")},
            )
            second_response = client.post(
                "/chat/agent",
                data={"prompt": "Question", "thread_id": thread_id},
                files={"file": ("second.pdf", b"second unique PDF", "application/pdf")},
            )

        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(second_response.status_code, 409)
        self.assertEqual(index_pdf.await_count, 1)

    def test_pinecone_citations_expose_filename_and_matched_text(self):
        class FakeClient:
            async def chat(self, **kwargs):
                async def stream():
                    yield SimpleNamespace(
                        message=SimpleNamespace(content="Answer")
                    )

                return stream()

            async def close(self):
                pass

        passage = PineconePassage(
            "Matched Pinecone passage",
            "document-id",
            {"filename": "guide.pdf"},
        )
        with (
            patch("ragbot_backend.search_pinecone", new_callable=AsyncMock) as search,
            patch("ragbot_backend.AsyncClient", return_value=FakeClient()),
            TestClient(app) as client,
        ):
            search.return_value = [passage]
            response = client.post("/chat/pinecone", data={"prompt": "Question"})

        self.assertEqual(response.status_code, 200)
        citation = _citation_payload(response)[0]
        self.assertEqual(citation["filename"], "guide.pdf")
        self.assertEqual(citation["text"], "Matched Pinecone passage")
        self.assertEqual(citation["source"], 1)

    def test_pinecone_does_not_emit_citations_when_retrieval_is_empty(self):
        with (
            patch("ragbot_backend.search_pinecone", new_callable=AsyncMock) as search,
            TestClient(app) as client,
        ):
            search.return_value = []
            response = client.post("/chat/pinecone", data={"prompt": "Question"})

        self.assertEqual(response.status_code, 200)
        events = _events(response)
        self.assertFalse(any("citations" in event for event in events))
        self.assertIn(NO_PINECONE_CONTEXT, response.text)

    def test_agent_citations_expose_filename_and_matched_text(self):
        search_tools = []

        class FakeAgent:
            async def astream(self, messages, config, stream_mode, version):
                await search_tools[0].ainvoke({"query": "Question"})
                if False:
                    yield None

        def make_agent(**kwargs):
            search_tools.append(kwargs["tools"][0])
            return FakeAgent()

        retriever = type(
            "FakeRetriever",
            (),
            {
                "search_with_citations": AsyncMock(
                    return_value=(
                        "Matched agent passage",
                        [{"page": 2, "text": "Matched agent passage", "relevance": 0.9}],
                    )
                )
            },
        )()
        with (
            patch("ragbot_backend.create_agent", side_effect=make_agent),
            patch(
                "ragbot_backend.PDFRetriever.from_pdf",
                new_callable=AsyncMock,
                return_value=retriever,
            ),
            TestClient(app) as client,
        ):
            response = client.post(
                "/chat/agent",
                data={"prompt": "Question"},
                files={"file": ("uploaded-guide.pdf", b"pdf bytes", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        citation = _citation_payload(response)[0]
        self.assertEqual(citation["filename"], "uploaded-guide.pdf")
        self.assertEqual(citation["text"], "Matched agent passage")
        self.assertEqual(citation["source"], "uploaded-guide.pdf")

    def test_agent_does_not_emit_citations_when_retrieval_has_no_matches(self):
        search_tools = []

        class FakeAgent:
            async def astream(self, messages, config, stream_mode, version):
                await search_tools[0].ainvoke({"query": "Question"})
                if False:
                    yield None

        def make_agent(**kwargs):
            search_tools.append(kwargs["tools"][0])
            return FakeAgent()

        retriever = type(
            "FakeRetriever",
            (),
            {
                "search_with_citations": AsyncMock(
                    return_value=(
                        NO_RELEVANT_CONTEXT,
                        [],
                    )
                )
            },
        )()
        with (
            patch("ragbot_backend.create_agent", side_effect=make_agent),
            patch(
                "ragbot_backend.PDFRetriever.from_pdf",
                new_callable=AsyncMock,
                return_value=retriever,
            ),
            TestClient(app) as client,
        ):
            response = client.post(
                "/chat/agent",
                data={"prompt": "Question"},
                files={
                    "file": (
                        "uploaded-guide.pdf",
                        b"pdf bytes with no relevant matches",
                        "application/pdf",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            any("citations" in event for event in _events(response)),
            response.text,
        )
