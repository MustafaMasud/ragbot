import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from ragbot_backend import app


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
