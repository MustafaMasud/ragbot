import numpy as np
from typing import Sequence


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    vector_a = np.asarray(vec_a, dtype=np.float64)
    vector_b = np.asarray(vec_b, dtype=np.float64)
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / denominator)


def cosine_scores(
    query_embedding: Sequence[float],
    chunk_embeddings: Sequence[Sequence[float]],
    document_count: int,
) -> np.ndarray:
    query_vector = np.asarray(query_embedding, dtype=np.float64)
    document_vectors = np.asarray(chunk_embeddings, dtype=np.float64)
    if (
        document_vectors.ndim != 2
        or document_vectors.shape[0] != document_count
        or document_vectors.shape[1] != query_vector.size
    ):
        raise RuntimeError("Embedding model returned inconsistent vector dimensions.")

    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_vectors, axis=1)
    denominator = document_norms * query_norm
    return np.divide(
        document_vectors @ query_vector,
        denominator,
        out=np.zeros(document_count, dtype=np.float64),
        where=denominator != 0,
    )


_cosine_similarity = cosine_similarity
_cosine_scores = cosine_scores
