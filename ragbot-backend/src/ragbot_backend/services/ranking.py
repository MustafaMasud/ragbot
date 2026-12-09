from typing import Sequence

import numpy as np

from ragbot_backend.config import settings

from .bm25 import bm25_scores
from .cosine import cosine_scores


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    minimum = float(np.min(scores))
    maximum = float(np.max(scores))
    if maximum == minimum:
        return np.zeros_like(scores)
    return (scores - minimum) / (maximum - minimum)


def rank_chunks(
    query: str,
    chunks: Sequence[object],
    query_embedding: Sequence[float],
    chunk_embeddings: Sequence[Sequence[float]],
    limit: int,
    min_cosine_similarity: float = settings.pdf_min_cosine_similarity,
) -> list[tuple[object, float]]:
    if not chunks:
        return []

    bm25_scores_for_chunks = bm25_scores(query, chunks)
    cosine_scores_for_chunks = cosine_scores(
        query_embedding=query_embedding,
        chunk_embeddings=chunk_embeddings,
        document_count=len(chunks),
    )
    hybrid_scores = settings.pdf_bm25_weight * normalize_scores(
        bm25_scores_for_chunks
    )
    hybrid_scores += settings.pdf_cosine_weight * normalize_scores(
        cosine_scores_for_chunks
    )

    eligible_indices = [
        index
        for index, score in enumerate(cosine_scores_for_chunks)
        if score >= min_cosine_similarity
    ]
    if not eligible_indices:
        return []

    indices = sorted(
        eligible_indices,
        key=lambda index: (
            -float(hybrid_scores[index]),
            index,
        ),
    )
    return [
        (chunks[index], float(hybrid_scores[index]))
        for index in indices[:limit]
    ]


_normalize_scores = normalize_scores
_rank_chunks = rank_chunks
