import asyncio
import math
import time

import structlog

from pinecone.exceptions import PineconeException

from ragbot_backend.config import settings

logger = structlog.get_logger("ragbot_backend.pinecone")

NO_PINECONE_CONTEXT = (
    "I couldn't find relevant information in the indexed documents "
    "to answer that question."
)

_PINECONE_METADATA_FIELDS = (
    "title",
    "source",
    "url",
    "filename",
    "name",
    "page",
    "page_number",
    "chunk",
    "chunk_index",
)


class PineconeRetrievalError(RuntimeError):
    pass


def _source_filename(metadata: dict[str, object]) -> str:
    for field in ("filename", "source", "title", "name"):
        value = metadata.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


class PineconePassage(str):
    def __new__(
        cls,
        text: str,
        source_id: str,
        metadata: dict[str, object] | None = None,
    ):
        passage = super().__new__(cls, text)
        passage.source_id = source_id
        passage.metadata = metadata or {}
        passage.filename = _source_filename(passage.metadata)
        return passage


def _match_field(match: object, field: str) -> object:
    get_field = getattr(match, "get", None)
    if callable(get_field):
        value = get_field(field)
    else:
        value = getattr(match, field, None)
    if value is None:
        fields = getattr(match, "fields", None)
        if fields is None and callable(get_field):
            fields = get_field("fields")
        if isinstance(fields, dict):
            value = fields.get(field)
    return value


def _document_id(match: object) -> str:
    document_id = getattr(match, "_id", None)
    if not isinstance(document_id, str) or not document_id:
        document_id = _match_field(match, "id")
    if not isinstance(document_id, str) or not document_id:
        document_id = _match_field(match, "_id")
    if not isinstance(document_id, str) or not document_id:
        raise PineconeRetrievalError(
            "Pinecone returned a result without a document ID."
        )
    return document_id


def _reciprocal_rank_fusion(
    ranked_lists: list[list[object]],
    limit: int,
) -> list[PineconePassage]:
    scores: dict[str, float] = {}
    passages: dict[str, PineconePassage] = {}

    for matches in ranked_lists:
        seen_ids = set()
        for rank, match in enumerate(matches, start=1):
            document_id = _document_id(match)
            if document_id in seen_ids:
                continue
            seen_ids.add(document_id)

            text = _match_field(match, settings.pinecone_text_field)
            if not isinstance(text, str) or not text.strip():
                raise PineconeRetrievalError(
                    f"Pinecone result {document_id!r} has no usable text field."
                )

            scores[document_id] = scores.get(document_id, 0.0) + 1 / (60 + rank)
            metadata = {
                field: value
                for field in _PINECONE_METADATA_FIELDS
                if isinstance(value := _match_field(match, field), (str, int, float))
                and str(value).strip()
            }
            passages.setdefault(
                document_id,
                PineconePassage(
                    text=text.strip(),
                    source_id=document_id,
                    metadata=metadata,
                ),
            )

    ordered_ids = sorted(scores, key=lambda item: -scores[item])
    return [passages[document_id] for document_id in ordered_ids[:limit]]


def _search(query: str) -> list[PineconePassage]:
    from ragbot_backend.db import index

    text_response = index.documents.search(
        namespace=settings.pinecone_namespace,
        top_k=settings.pinecone_fetch_limit,
        score_by=[
            {
                "type": "text",
                "fields": [settings.pinecone_text_field],
                "query": query,
            }
        ],
        include_fields=[
            settings.pinecone_text_field,
            *_PINECONE_METADATA_FIELDS,
        ],
    )
    dense_response = index.documents.search(
        namespace=settings.pinecone_namespace,
        top_k=settings.pinecone_fetch_limit,
        score_by=[
            {
                "type": "embed",
                "fields": [settings.pinecone_text_field],
                "query": query,
            }
        ],
        include_fields=[
            settings.pinecone_text_field,
            *_PINECONE_METADATA_FIELDS,
        ],
    )

    eligible_ids = set()
    for match in dense_response.matches:
        score = _match_field(match, "_score")
        if (
            isinstance(score, (int, float))
            and math.isfinite(score)
            and score >= settings.pinecone_min_semantic_score
        ):
            eligible_ids.add(_document_id(match))

    if not eligible_ids:
        return []

    text_matches = [
        match
        for match in text_response.matches
        if _document_id(match) in eligible_ids
    ]
    semantic_matches = [
        match
        for match in dense_response.matches
        if _document_id(match) in eligible_ids
    ]
    return _reciprocal_rank_fusion(
        [text_matches, semantic_matches],
        limit=settings.pinecone_result_limit,
    )


async def search_pinecone(query: str) -> list[PineconePassage]:
    started = time.perf_counter()
    try:
        passages = await asyncio.to_thread(_search, query)
    except PineconeException as error:
        logger.exception(
            "pinecone_search_failed",
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            error_type=type(error).__name__,
        )
        raise PineconeRetrievalError("Pinecone search failed.") from error

    logger.info(
        "pinecone_search_completed",
        result_count=len(passages),
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return passages
