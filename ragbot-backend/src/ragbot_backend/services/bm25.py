from collections import Counter
import math
import re
from typing import Sequence

import numpy as np

from ragbot_backend.config import settings


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def bm25_scores(query: str, chunks: Sequence[object]) -> np.ndarray:
    query_terms = set(TOKEN_PATTERN.findall(query.lower()))
    document_terms = [
        TOKEN_PATTERN.findall(str(getattr(chunk, "text", chunk)).lower())
        for chunk in chunks
    ]
    document_frequencies = Counter(
        term for terms in document_terms for term in set(terms)
    )
    document_count = len(document_terms)
    if document_count == 0:
        return np.zeros(0, dtype=np.float64)

    average_length = sum(map(len, document_terms)) / document_count
    scores = np.zeros(document_count, dtype=np.float64)
    k1 = settings.bm25_k1
    b = settings.bm25_b

    if average_length == 0:
        return scores

    for index, terms in enumerate(document_terms):
        term_frequencies = Counter(terms)
        for term in query_terms:
            frequency = term_frequencies[term]
            if frequency == 0:
                continue

            inverse_document_frequency = math.log(
                1
                + (document_count - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            length_normalization = k1 * (
                1 - b + b * len(terms) / average_length
            )
            scores[index] += (
                inverse_document_frequency
                * frequency
                * (k1 + 1)
                / (frequency + length_normalization)
            )

    return scores


_bm25_scores = bm25_scores
