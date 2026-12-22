import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator
import structlog

from ragbot_backend.config import settings
from ragbot_backend.evaluation import CriterionAssessment, JudgeAssessment, judge_response
from ragbot_backend.logging_config import configure_logging

logger = structlog.get_logger("ragbot_backend.evaluation")


CRITERIA = (
    "groundedness",
    "relevance",
    "answer_correctness",
    "instruction_following",
    "reasoning_quality",
    "citation_support",
)


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    endpoint: Literal["pinecone", "agent"]
    prompt: str = Field(min_length=1)
    expected_behavior: str = Field(min_length=1)
    pdf_path: Path | None = None
    minimum_score: int = Field(default=4, ge=1, le=5)

    @model_validator(mode="after")
    def validate_pdf_path(self) -> Self:
        if self.endpoint == "agent" and self.pdf_path is None:
            raise ValueError("Agent evaluation cases must provide pdf_path.")
        if self.endpoint == "pinecone" and self.pdf_path is not None:
            raise ValueError("Pinecone evaluation cases cannot provide pdf_path.")
        return self


class EvaluationResult(BaseModel):
    case_id: str
    passed: bool
    minimum_score: int
    mean_score: float
    criteria: dict[str, CriterionAssessment]
    summary: str


def load_cases(path: Path) -> list[EvaluationCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("The evaluation file must contain a 'cases' array.")
    cases = [EvaluationCase.model_validate(item) for item in data["cases"]]
    if not cases:
        raise ValueError("The evaluation file must contain at least one case.")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Evaluation case_id values must be unique.")

    resolved_cases = []
    for case in cases:
        pdf_path = case.pdf_path
        if pdf_path is not None and not pdf_path.is_absolute():
            pdf_path = (path.parent / pdf_path).resolve()
            case = case.model_copy(update={"pdf_path": pdf_path})
        resolved_cases.append(case)
    return resolved_cases


async def _read_sse_response(
    response: httpx.Response,
) -> tuple[str, list[dict[str, object]]]:
    response.raise_for_status()
    answer_chunks: list[str] = []
    citations: list[dict[str, object]] = []

    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        event_data = line.removeprefix("data:").strip()
        if event_data == "[DONE]":
            break
        try:
            payload = json.loads(event_data)
        except json.JSONDecodeError as error:
            raise ValueError("The backend returned malformed SSE JSON.") from error
        if not isinstance(payload, dict):
            raise ValueError("The backend returned an invalid SSE event.")
        if "error" in payload:
            raise RuntimeError(f"The backend returned an error event: {payload['error']}")

        text = payload.get("text")
        if text is not None:
            if not isinstance(text, str):
                raise ValueError("The backend returned a non-string text event.")
            answer_chunks.append(text)

        event_citations = payload.get("citations")
        if event_citations is not None:
            if not isinstance(event_citations, list) or not all(
                isinstance(item, dict) and isinstance(item.get("text"), str)
                for item in event_citations
            ):
                raise ValueError("The backend returned invalid citation data.")
            citations.extend(event_citations)

    answer = "".join(answer_chunks)
    if not answer.strip():
        raise ValueError("The backend completed without returning an answer.")
    return answer, citations


async def _fetch_answer(
    client: httpx.AsyncClient,
    case: EvaluationCase,
) -> tuple[str, list[dict[str, object]]]:
    if case.endpoint == "pinecone":
        async with client.stream(
            "POST",
            "/chat/pinecone",
            data={"prompt": case.prompt},
        ) as response:
            return await _read_sse_response(response)

    if case.pdf_path is None:
        raise ValueError("Agent evaluation cases must provide pdf_path.")
    if not case.pdf_path.is_file():
        raise FileNotFoundError(f"PDF fixture does not exist: {case.pdf_path}")

    with case.pdf_path.open("rb") as pdf_file:
        async with client.stream(
            "POST",
            "/chat/agent",
            data={"prompt": case.prompt, "thread_id": str(uuid4())},
            files={
                "file": (
                    case.pdf_path.name,
                    pdf_file,
                    "application/pdf",
                )
            },
        ) as response:
            return await _read_sse_response(response)


async def evaluate_case(
    client: httpx.AsyncClient,
    case: EvaluationCase,
    judge_model: str,
) -> EvaluationResult:
    started = time.perf_counter()
    logger.info(
        "evaluation_case_started",
        case_id=case.case_id,
        endpoint=case.endpoint,
    )
    answer, citations = await _fetch_answer(client, case)
    context: list[str] = []
    for citation in citations:
        text = citation.get("text")
        if not isinstance(text, str):
            raise ValueError("The backend returned a citation without text.")
        context.append(text)
    assessment = await judge_response(
        model=judge_model,
        prompt=case.prompt,
        answer=answer,
        context=context,
        citations=citations,
        expected_behavior=case.expected_behavior,
    )
    criteria = {name: getattr(assessment, name) for name in CRITERIA}
    mean_score = sum(item.score for item in criteria.values()) / len(criteria)
    result = EvaluationResult(
        case_id=case.case_id,
        passed=all(item.score >= case.minimum_score for item in criteria.values()),
        minimum_score=case.minimum_score,
        mean_score=round(mean_score, 2),
        criteria=criteria,
        summary=assessment.summary,
    )
    logger.info(
        "evaluation_case_completed",
        case_id=case.case_id,
        endpoint=case.endpoint,
        passed=result.passed,
        mean_score=result.mean_score,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return result


async def run_evaluations(
    cases: list[EvaluationCase],
    *,
    backend_url: str,
    judge_model: str,
) -> list[EvaluationResult]:
    async with httpx.AsyncClient(base_url=backend_url, timeout=None) as client:
        results = []
        for case in cases:
            try:
                results.append(await evaluate_case(client, case, judge_model))
            except Exception as error:
                logger.exception(
                    "evaluation_case_failed",
                    case_id=case.case_id,
                    endpoint=case.endpoint,
                    error_type=type(error).__name__,
                )
                raise
        return results


def main() -> int:
    configure_logging(settings.log_level)
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Evaluate Ragbot chat responses with an Ollama LLM judge."
    )
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument(
        "--backend-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running Ragbot backend.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the JSON evaluation report.",
    )
    args = parser.parse_args()

    if not settings.ollama_judge_model:
        parser.error("Set OLLAMA_JUDGE_MODEL to the Ollama model used for judging.")

    cases = load_cases(args.cases)
    results = asyncio.run(
        run_evaluations(
            cases,
            backend_url=args.backend_url,
            judge_model=settings.ollama_judge_model,
        )
    )
    report = json.dumps(
        {
            "judge_model": settings.ollama_judge_model,
            "results": [result.model_dump(mode="json") for result in results],
            "passed": all(result.passed for result in results),
        },
        ensure_ascii=False,
        indent=2,
    )
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
    logger.info(
        "evaluation_run_completed",
        case_count=len(results),
        passed=all(result.passed for result in results),
        duration_ms=round((time.perf_counter() - run_started) * 1000, 2),
    )
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
