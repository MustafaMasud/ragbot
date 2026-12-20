import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import ValidationError

from ragbot_backend.eval_runner import (
    EvaluationCase,
    _fetch_answer,
    evaluate_case,
    load_cases,
)
from ragbot_backend.evaluation import CriterionAssessment, JudgeAssessment


def judge_assessment(score):
    criterion = CriterionAssessment(score=score, rationale="Evidence-based assessment.")
    return JudgeAssessment(
        groundedness=criterion,
        relevance=criterion,
        answer_correctness=criterion,
        instruction_following=criterion,
        reasoning_quality=criterion,
        citation_support=criterion,
        summary="Assessment summary.",
    )


class EvaluationRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_fetches_sse_responses_from_both_chat_endpoints(self):
        requests = []
        event_stream = (
            'data: {"text":"Grounded "}\n\n'
            'data: {"text":"answer"}\n\n'
            'data: {"text":"","citations":[{"text":"Evidence","page":1}]}\n\n'
            "data: [DONE]\n\n"
        )

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, content=event_stream)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://backend.test",
            transport=transport,
        ) as client:
            pinecone_case = EvaluationCase(
                case_id="pinecone",
                endpoint="pinecone",
                prompt="Question",
                expected_behavior="Use indexed evidence.",
            )
            pinecone_answer, pinecone_citations = await _fetch_answer(
                client,
                pinecone_case,
            )

            with tempfile.TemporaryDirectory() as directory:
                pdf_path = Path(directory) / "document.pdf"
                pdf_path.write_bytes(b"test PDF bytes")
                agent_case = EvaluationCase(
                    case_id="agent",
                    endpoint="agent",
                    prompt="Question",
                    expected_behavior="Use PDF evidence.",
                    pdf_path=pdf_path,
                )
                agent_answer, agent_citations = await _fetch_answer(
                    client,
                    agent_case,
                )
                agent_request_body = requests[1].content.decode()

        self.assertEqual(pinecone_answer, "Grounded answer")
        self.assertEqual(agent_answer, "Grounded answer")
        self.assertEqual(pinecone_citations[0]["text"], "Evidence")
        self.assertEqual(agent_citations[0]["page"], 1)
        self.assertEqual(
            [request.url.path for request in requests],
            ["/chat/pinecone", "/chat/agent"],
        )
        self.assertIn("document.pdf", agent_request_body)
        self.assertIn("thread_id", agent_request_body)

    async def test_agent_case_requires_a_pdf(self):
        with self.assertRaises(ValidationError):
            EvaluationCase(
                case_id="agent",
                endpoint="agent",
                prompt="Question",
                expected_behavior="Use PDF evidence.",
            )

    async def test_case_file_resolves_pdf_paths_relative_to_its_location(self):
        with tempfile.TemporaryDirectory() as directory:
            case_file = Path(directory) / "cases.json"
            case_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "case_id": "agent",
                                "endpoint": "agent",
                                "prompt": "Question",
                                "expected_behavior": "Use PDF evidence.",
                                "pdf_path": "documents/example.pdf",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            cases = load_cases(case_file)

        self.assertEqual(
            cases[0].pdf_path,
            (case_file.parent / "documents/example.pdf").resolve(),
        )

    async def test_evaluation_fails_when_a_criterion_misses_threshold(self):
        case = EvaluationCase(
            case_id="low-score",
            endpoint="pinecone",
            prompt="Question",
            expected_behavior="Use indexed evidence.",
            minimum_score=4,
        )
        client = SimpleNamespace()
        assessment = judge_assessment(score=3)

        with (
            patch(
                "ragbot_backend.eval_runner._fetch_answer",
                new_callable=AsyncMock,
                return_value=("Answer", [{"text": "Evidence"}]),
            ),
            patch(
                "ragbot_backend.eval_runner.judge_response",
                new_callable=AsyncMock,
                return_value=assessment,
            ) as judge,
        ):
            result = await evaluate_case(client, case, "judge-model")

        self.assertFalse(result.passed)
        self.assertEqual(result.mean_score, 3)
        self.assertEqual(result.criteria["citation_support"].score, 3)
        self.assertEqual(judge.await_args.kwargs["context"], ["Evidence"])
