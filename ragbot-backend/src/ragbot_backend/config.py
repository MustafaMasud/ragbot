import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_FILE)


def _required_string(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise ValueError(f"{name} must be set in the environment or .env file.")
    return value.strip()


def _required_int(name: str) -> int:
    value = _required_string(name)
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error


def _required_float(name: str) -> float:
    value = _required_string(name)
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error


def _optional_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error


def _required_bool(name: str) -> bool:
    value = _required_string(name).lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be 'true' or 'false'.")
    return value == "true"


def _required_list(name: str) -> tuple[str, ...]:
    values = [value.strip() for value in _required_string(name).split(",")]
    if not all(values):
        raise ValueError(f"{name} must be a comma-separated list of non-empty values.")
    return tuple(values)


@dataclass(frozen=True)
class Settings:
    log_level: str
    pinecone_api_key: str | None
    pinecone_index_name: str
    pinecone_namespace: str
    pinecone_text_field: str
    pinecone_fetch_limit: int
    pinecone_result_limit: int
    pinecone_min_semantic_score: float
    ollama_chat_model: str
    ollama_embedding_model: str
    ollama_judge_model: str | None
    pdf_retriever_cache_limit: int
    pdf_chunk_size: int
    pdf_chunk_overlap: int
    pdf_embedding_batch_size: int
    pdf_result_limit: int
    pdf_min_cosine_similarity: float
    pdf_bm25_weight: float
    pdf_cosine_weight: float
    bm25_k1: float
    bm25_b: float
    cors_allow_origins: tuple[str, ...]
    cors_allow_credentials: bool
    cors_allow_methods: tuple[str, ...]
    cors_allow_headers: tuple[str, ...]


def _load_settings() -> Settings:
    api_key = os.getenv("PINECONE_API_KEY")
    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    supported_log_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
    if log_level not in supported_log_levels:
        raise ValueError(
            "LOG_LEVEL must be one of: "
            + ", ".join(sorted(supported_log_levels))
            + "."
        )
    settings = Settings(
        log_level=log_level,
        pinecone_api_key=api_key.strip() if api_key and api_key.strip() else None,
        pinecone_index_name=_required_string("PINECONE_INDEX_NAME"),
        pinecone_namespace=_required_string("PINECONE_NAMESPACE"),
        pinecone_text_field=_required_string("PINECONE_TEXT_FIELD"),
        pinecone_fetch_limit=_required_int("PINECONE_FETCH_LIMIT"),
        pinecone_result_limit=_required_int("PINECONE_RESULT_LIMIT"),
        pinecone_min_semantic_score=_optional_float(
            "PINECONE_MIN_SEMANTIC_SCORE",
            0.60,
        ),
        ollama_chat_model=_required_string("OLLAMA_CHAT_MODEL"),
        ollama_embedding_model=_required_string("OLLAMA_EMBEDDING_MODEL"),
        ollama_judge_model=(
            os.getenv("OLLAMA_JUDGE_MODEL", "").strip() or None
        ),
        pdf_retriever_cache_limit=_required_int("PDF_RETRIEVER_CACHE_LIMIT"),
        pdf_chunk_size=_required_int("PDF_CHUNK_SIZE"),
        pdf_chunk_overlap=_required_int("PDF_CHUNK_OVERLAP"),
        pdf_embedding_batch_size=_required_int("PDF_EMBEDDING_BATCH_SIZE"),
        pdf_result_limit=_required_int("PDF_RESULT_LIMIT"),
        pdf_min_cosine_similarity=_required_float("PDF_MIN_COSINE_SIMILARITY"),
        pdf_bm25_weight=_required_float("PDF_BM25_WEIGHT"),
        pdf_cosine_weight=_required_float("PDF_COSINE_WEIGHT"),
        bm25_k1=_required_float("BM25_K1"),
        bm25_b=_required_float("BM25_B"),
        cors_allow_origins=_required_list("CORS_ALLOW_ORIGINS"),
        cors_allow_credentials=_required_bool("CORS_ALLOW_CREDENTIALS"),
        cors_allow_methods=_required_list("CORS_ALLOW_METHODS"),
        cors_allow_headers=_required_list("CORS_ALLOW_HEADERS"),
    )

    positive_values = {
        "PINECONE_FETCH_LIMIT": settings.pinecone_fetch_limit,
        "PINECONE_RESULT_LIMIT": settings.pinecone_result_limit,
        "PDF_RETRIEVER_CACHE_LIMIT": settings.pdf_retriever_cache_limit,
        "PDF_CHUNK_SIZE": settings.pdf_chunk_size,
        "PDF_EMBEDDING_BATCH_SIZE": settings.pdf_embedding_batch_size,
        "PDF_RESULT_LIMIT": settings.pdf_result_limit,
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    if settings.pinecone_result_limit > settings.pinecone_fetch_limit:
        raise ValueError(
            "PINECONE_RESULT_LIMIT cannot exceed PINECONE_FETCH_LIMIT."
        )
    if not 0 <= settings.pinecone_min_semantic_score <= 1:
        raise ValueError(
            "PINECONE_MIN_SEMANTIC_SCORE must be between 0 and 1."
        )
    if not 0 <= settings.pdf_chunk_overlap < settings.pdf_chunk_size:
        raise ValueError(
            "PDF_CHUNK_OVERLAP must be non-negative and less than PDF_CHUNK_SIZE."
        )
    if not 0 <= settings.pdf_min_cosine_similarity <= 1:
        raise ValueError("PDF_MIN_COSINE_SIMILARITY must be between 0 and 1.")
    if not 0 <= settings.pdf_bm25_weight <= 1:
        raise ValueError("PDF_BM25_WEIGHT must be between 0 and 1.")
    if not 0 <= settings.pdf_cosine_weight <= 1:
        raise ValueError("PDF_COSINE_WEIGHT must be between 0 and 1.")
    if not math.isclose(
        settings.pdf_bm25_weight + settings.pdf_cosine_weight,
        1.0,
    ):
        raise ValueError("PDF_BM25_WEIGHT and PDF_COSINE_WEIGHT must sum to 1.")
    if settings.bm25_k1 <= 0:
        raise ValueError("BM25_K1 must be greater than zero.")
    if not 0 <= settings.bm25_b <= 1:
        raise ValueError("BM25_B must be between 0 and 1.")

    return settings


settings = _load_settings()
