from dataclasses import dataclass
from io import BytesIO
import time

import structlog

from ollama import AsyncClient
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ragbot_backend.config import settings

from .bm25 import bm25_scores
from .cosine import cosine_scores
from .ranking import rank_chunks

logger = structlog.get_logger("ragbot_backend.pdf")


NO_RELEVANT_CONTEXT = (
    "I couldn't find relevant information in the uploaded PDF to answer that question."
)


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int


def _split_page(text: str, page: int) -> list[TextChunk]:
    normalized_text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(normalized_text):
        end = min(start + settings.pdf_chunk_size, len(normalized_text))
        if end < len(normalized_text):
            boundary = normalized_text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk_text = normalized_text[start:end].strip()
        if chunk_text:
            chunks.append(TextChunk(text=chunk_text, page=page))

        if end == len(normalized_text):
            break
        start = max(start + 1, end - settings.pdf_chunk_overlap)

    return chunks


_bm25_scores = bm25_scores
_cosine_scores = cosine_scores
_rank_chunks = rank_chunks


class PDFRetriever:
    def __init__(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ):
        self._chunks = chunks
        self._embeddings = embeddings

    @classmethod
    async def from_pdf(cls, pdf_bytes: bytes) -> "PDFRetriever":
        started = time.perf_counter()
        try:
            reader = PdfReader(BytesIO(pdf_bytes))
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("Password-protected PDFs are not supported.")
            chunks = [
                chunk
                for page_number, page in enumerate(reader.pages, start=1)
                for chunk in _split_page(page.extract_text() or "", page_number)
            ]
        except PdfReadError as error:
            logger.exception(
                "pdf_parse_failed",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                error_type=type(error).__name__,
            )
            raise ValueError("The uploaded file is not a readable PDF.") from error

        if not chunks:
            logger.warning(
                "pdf_indexing_rejected",
                reason="no_selectable_text",
            )
            raise ValueError(
                "No selectable text was found in the PDF. Scanned PDFs require OCR."
            )

        client = AsyncClient()
        embeddings = []
        try:
            for start in range(0, len(chunks), settings.pdf_embedding_batch_size):
                batch = chunks[start : start + settings.pdf_embedding_batch_size]
                response = await client.embed(
                    model=settings.ollama_embedding_model,
                    input=[chunk.text for chunk in batch],
                )
                embeddings.extend(response.embeddings)
        finally:
            await client.close()

        if len(embeddings) != len(chunks):
            logger.error(
                "pdf_embedding_incomplete",
                chunk_count=len(chunks),
                embedding_count=len(embeddings),
            )
            raise RuntimeError("Ollama returned an incomplete set of PDF embeddings.")

        logger.info(
            "pdf_retriever_built",
            page_count=len(reader.pages),
            chunk_count=len(chunks),
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return cls(chunks=chunks, embeddings=embeddings)

    async def search(
        self, query: str, limit: int = settings.pdf_result_limit
    ) -> str:
        context, _ = await self.search_with_citations(query, limit)
        return context

    async def search_with_citations(
        self, query: str, limit: int = settings.pdf_result_limit
    ) -> tuple[str, list[dict[str, object]]]:
        started = time.perf_counter()
        client = AsyncClient()
        try:
            response = await client.embed(
                model=settings.ollama_embedding_model,
                input=query,
            )
        finally:
            await client.close()

        if not response.embeddings:
            raise RuntimeError("Ollama returned no embedding for the search query.")

        matches = _rank_chunks(
            query=query,
            chunks=self._chunks,
            query_embedding=response.embeddings[0],
            chunk_embeddings=self._embeddings,
            limit=limit,
        )
        if not matches:
            logger.info(
                "pdf_search_completed",
                result_count=0,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return NO_RELEVANT_CONTEXT, []

        citations = [
            {
                "page": chunk.page,
                "text": chunk.text,
                "relevance": round(score, 3),
            }
            for chunk, score in matches
        ]
        context = "\n\n".join(
            f"[Page {citation['page']}; relevance {citation['relevance']:.3f}]\n"
            f"{citation['text']}"
            for citation in citations
        )
        logger.info(
            "pdf_search_completed",
            result_count=len(citations),
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return context, citations
