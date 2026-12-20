import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ragbot_backend.evaluation import (
    CriterionAssessment,
    JudgeAssessment,
    judge_response,
)


def assessment_json(score=4):
    return JudgeAssessment(
        groundedness=CriterionAssessment(score=score, rationale="Supported by context."),
        relevance=CriterionAssessment(score=score, rationale="Addresses the prompt."),
        answer_correctness=CriterionAssessment(
            score=score,
            rationale="Consistent with the expected behavior.",
        ),
        instruction_following=CriterionAssessment(
            score=score,
            rationale="Follows the request.",
        ),
        reasoning_quality=CriterionAssessment(
            score=score,
            rationale="Conclusion follows from evidence.",
        ),
        citation_support=CriterionAssessment(
            score=score,
            rationale="Citations support the claims.",
        ),
        summary="The response meets the expected behavior.",
    ).model_dump_json()


class JudgeResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_validated_structured_assessment(self):
        client = SimpleNamespace(
            chat=AsyncMock(
                return_value=SimpleNamespace(
                    message=SimpleNamespace(content=assessment_json())
                )
            ),
            close=AsyncMock(),
        )

        with patch("ragbot_backend.evaluation.AsyncClient", return_value=client):
            result = await judge_response(
                model="judge-model",
                prompt="Question",
                answer="Answer",
                context=["Evidence"],
                citations=[{"text": "Evidence", "page": 1}],
                expected_behavior="Answer from evidence.",
            )

        self.assertEqual(result.groundedness.score, 4)
        client.chat.assert_awaited_once()
        client.close.assert_awaited_once()

    async def test_rejects_empty_judge_output(self):
        client = SimpleNamespace(
            chat=AsyncMock(
                return_value=SimpleNamespace(
                    message=SimpleNamespace(content="")
                )
            ),
            close=AsyncMock(),
        )

        with (
            patch("ragbot_backend.evaluation.AsyncClient", return_value=client),
            self.assertRaisesRegex(ValueError, "empty assessment"),
        ):
            await judge_response(
                model="judge-model",
                prompt="Question",
                answer="Answer",
                context=[],
                citations=[],
                expected_behavior="Admit when there is no evidence.",
            )

        client.close.assert_awaited_once()
