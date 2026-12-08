from dataclasses import dataclass
from io import BytesIO

from ollama import AsyncClient
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .bm25 import bm25_scores
from .cosine import cosine_scores
from .ranking import rank_chunks


EMBEDDING_MODEL = "nomic-embed-text"
NO_RELEVANT_CONTEXT = (
    "I couldn't find relevant information in the uploaded PDF to answer that question."
)
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 32


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int


def _split_page(text: str, page: int) -> list[TextChunk]:
    normalized_text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(normalized_text):
        end = min(start + CHUNK_SIZE, len(normalized_text))
        if end < len(normalized_text):
            boundary = normalized_text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk_text = normalized_text[start:end].strip()
        if chunk_text:
            chunks.append(TextChunk(text=chunk_text, page=page))

        if end == len(normalized_text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)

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
            raise ValueError("The uploaded file is not a readable PDF.") from error

        if not chunks:
            raise ValueError(
                "No selectable text was found in the PDF. Scanned PDFs require OCR."
            )

        client = AsyncClient()
        embeddings = []
        try:
            for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
                response = await client.embed(
                    model=EMBEDDING_MODEL,
                    input=[chunk.text for chunk in batch],
                )
                embeddings.extend(response.embeddings)
        finally:
            await client.close()

        if len(embeddings) != len(chunks):
            raise RuntimeError("Ollama returned an incomplete set of PDF embeddings.")

        return cls(chunks=chunks, embeddings=embeddings)

    async def search(self, query: str, limit: int = 4) -> str:
        client = AsyncClient()
        try:
            response = await client.embed(model=EMBEDDING_MODEL, input=query)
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
            return NO_RELEVANT_CONTEXT

        return "\n\n".join(
            f"[Page {chunk.page}; relevance {score:.3f}]\n{chunk.text}"
            for chunk, score in matches
        )
