import json

from ollama import AsyncClient
from pydantic import BaseModel, ConfigDict, Field

from ragbot_backend.prompts import load_prompt


class CriterionAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=1)


class JudgeAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    groundedness: CriterionAssessment
    relevance: CriterionAssessment
    answer_correctness: CriterionAssessment
    instruction_following: CriterionAssessment
    reasoning_quality: CriterionAssessment
    citation_support: CriterionAssessment
    summary: str = Field(min_length=1)


async def judge_response(
    *,
    model: str,
    prompt: str,
    answer: str,
    context: list[str],
    citations: list[dict[str, object]],
    expected_behavior: str,
) -> JudgeAssessment:
    if not model.strip():
        raise ValueError("An Ollama judge model must be configured.")

    client = AsyncClient()
    try:
        response = await client.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": load_prompt("judge_prompt.md"),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "prompt": prompt,
                            "expected_behavior": expected_behavior,
                            "retrieved_context": context,
                            "citations": citations,
                            "answer": answer,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            format=JudgeAssessment.model_json_schema(),
            options={"temperature": 0},
        )
    finally:
        await client.close()

    content = response.message.content
    if not content:
        raise ValueError("The Ollama judge returned an empty assessment.")
    return JudgeAssessment.model_validate_json(content)
