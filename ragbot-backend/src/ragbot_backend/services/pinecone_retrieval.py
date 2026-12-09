import asyncio

from pinecone.exceptions import PineconeException

from ragbot_backend.config import settings

NO_PINECONE_CONTEXT = (
    "I couldn't find relevant information in the indexed documents "
    "to answer that question."
)


class PineconeRetrievalError(RuntimeError):
    pass


def _reciprocal_rank_fusion(
    ranked_lists: list[list[object]],
    limit: int,
) -> list[str]:
    scores: dict[str, float] = {}
    passages: dict[str, str] = {}

    for matches in ranked_lists:
        seen_ids = set()
        for rank, match in enumerate(matches, start=1):
            document_id = getattr(match, "_id", None)
            if not isinstance(document_id, str) or not document_id:
                raise PineconeRetrievalError(
                    "Pinecone returned a result without a document ID."
                )
            if document_id in seen_ids:
                continue
            seen_ids.add(document_id)

            get_field = getattr(match, "get", None)
            text = (
                get_field(settings.pinecone_text_field)
                if callable(get_field)
                else getattr(match, settings.pinecone_text_field, None)
            )
            if not isinstance(text, str) or not text.strip():
                raise PineconeRetrievalError(
                    f"Pinecone result {document_id!r} has no usable text field."
                )

            scores[document_id] = scores.get(document_id, 0.0) + 1 / (60 + rank)
            passages.setdefault(document_id, text.strip())

    ordered_ids = sorted(scores, key=lambda item: -scores[item])
    return [passages[document_id] for document_id in ordered_ids[:limit]]


def _search(query: str) -> list[str]:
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
        include_fields=[settings.pinecone_text_field],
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
        include_fields=[settings.pinecone_text_field],
    )
    return _reciprocal_rank_fusion(
        [text_response.matches, dense_response.matches],
        limit=settings.pinecone_result_limit,
    )


async def search_pinecone(query: str) -> list[str]:
    try:
        passages = await asyncio.to_thread(_search, query)
    except PineconeException as error:
        print(f"Pinecone search failed: {error}")
        raise PineconeRetrievalError("Pinecone search failed.") from error

    return passages
