import json
import time
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from ollama import AsyncClient
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.utils.uuid import uuid7
import structlog

from ragbot_backend.config import settings
from ragbot_backend.logging_config import configure_logging
from ragbot_backend.prompts import load_prompt
from ragbot_backend.services.retrieval import NO_RELEVANT_CONTEXT, PDFRetriever
from ragbot_backend.services.pinecone_retrieval import (
    NO_PINECONE_CONTEXT,
    PineconeRetrievalError,
    search_pinecone,
)

configure_logging(settings.log_level)
logger = structlog.get_logger("ragbot_backend")
logger.info("application_started", log_level=settings.log_level)

app = FastAPI()
memory_saver = InMemorySaver()
pdf_retriever_cache: OrderedDict[str, PDFRetriever] = OrderedDict()
thread_pdf_hashes: dict[UUID, str] = {}
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods,
    allow_headers=settings.cors_allow_headers,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    logger.info(
        "request_started",
        method=request.method,
        path=request.url.path,
    )
    try:
        response = await call_next(request)
    except Exception as error:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.exception(
            "request_failed",
            method=request.method,
            path=request.url.path,
            duration_ms=duration_ms,
            error_type=type(error).__name__,
        )
        structlog.contextvars.clear_contextvars()
        raise

    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["x-request-id"] = request_id
    logger.info(
        "request_completed",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=duration_ms,
    )
    structlog.contextvars.clear_contextvars()
    return response

# Health check endpoint
@app.get("/")
def health():
    return {"message": "OK"}

@app.post("/chat/pinecone")
async def stream_chat(prompt: str = Form(...)):
    started = time.perf_counter()
    logger.info("pinecone_chat_started")
    try:
        passages = await search_pinecone(prompt)
    except PineconeRetrievalError as error:
        logger.exception(
            "pinecone_chat_retrieval_failed",
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            error_type=type(error).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve context from Pinecone.",
        ) from error

    async def event_generator():
        logger.info(
            "pinecone_chat_stream_started",
            passage_count=len(passages),
        )
        if passages:
            indexed_passages = "\n\n---\n\n".join(
                f"[Source {index}: {passage.source_id}] {passage}"
                for index, passage in enumerate(passages, start=1)
            )
            system_prompt = load_prompt(
                "pinecone_prompt.md",
                indexed_passages=indexed_passages,
                no_pinecone_context=NO_PINECONE_CONTEXT,
            )
            client = AsyncClient()
            try:
                stream = await client.chat(
                    model=settings.ollama_chat_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    stream=True,
                )
                async for chunk in stream:
                    content = chunk.message.content
                    if content:
                        yield f"data: {json.dumps({'text': content})}\n\n"
                citations = [
                    {
                        "source": index,
                        "filename": passage.filename,
                        "id": passage.source_id,
                        "metadata": passage.metadata,
                        "text": str(passage),
                    }
                    for index, passage in enumerate(passages, start=1)
                ]
                yield f"data: {json.dumps({'text': '', 'citations': citations})}\n\n"
                logger.info(
                    "pinecone_chat_completed",
                    passage_count=len(passages),
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            finally:
                await client.close()
        else:
            yield f"data: {json.dumps({'text': NO_PINECONE_CONTEXT})}\n\n"
            logger.info(
                "pinecone_chat_completed",
                passage_count=0,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/chat/agent")
async def stream_agent_chat(
    request: Request,
    prompt: str = Form(...),
    file: UploadFile | None = File(default=None),
    thread_id: UUID | None = Form(default=None),
):
    started = time.perf_counter()
    logger.info("agent_chat_started", has_pdf=file is not None)
    tools = []
    system_prompt = load_prompt("ragbot_prompt.md")

    if file is not None:
        if Path(file.filename or "").suffix.lower() != ".pdf":
            logger.warning("agent_chat_rejected", reason="non_pdf_file")
            raise HTTPException(status_code=415, detail="Only PDF files are supported.")

        pdf_bytes = await file.read()
        pdf_hash = sha256(pdf_bytes).hexdigest()
        if thread_id is not None:
            existing_pdf_hash = thread_pdf_hashes.get(thread_id)
            if existing_pdf_hash is not None and existing_pdf_hash != pdf_hash:
                logger.warning("agent_chat_rejected", reason="thread_pdf_changed")
                raise HTTPException(
                    status_code=409,
                    detail="This chat already has a different PDF. Start a new chat to upload another document.",
                )

        cached = pdf_retriever_cache.get(pdf_hash)

        if cached is not None:
            retriever = cached
            pdf_retriever_cache.move_to_end(pdf_hash)
            logger.info("pdf_retriever_cache_hit", cache_size=len(pdf_retriever_cache))
        else:
            try:
                index_started = time.perf_counter()
                retriever = await PDFRetriever.from_pdf(pdf_bytes)
            except ValueError as error:
                logger.exception(
                    "pdf_indexing_failed",
                    duration_ms=round((time.perf_counter() - index_started) * 1000, 2),
                    error_type=type(error).__name__,
                )
                raise HTTPException(status_code=422, detail=str(error)) from error

            pdf_retriever_cache[pdf_hash] = retriever
            pdf_retriever_cache.move_to_end(pdf_hash)
            if len(pdf_retriever_cache) > settings.pdf_retriever_cache_limit:
                pdf_retriever_cache.popitem(last=False)
            logger.info(
                "pdf_indexed",
                duration_ms=round((time.perf_counter() - index_started) * 1000, 2),
                cache_size=len(pdf_retriever_cache),
            )

        if thread_id is not None:
            thread_pdf_hashes[thread_id] = pdf_hash

        retrieved_citations: list[dict[str, object]] = []

        @tool
        async def search_pdf(query: str) -> str:
            """Find the most relevant passages in the uploaded PDF for a query."""
            search_started = time.perf_counter()
            context, citations = await retriever.search_with_citations(query)
            filename = file.filename or "uploaded.pdf"
            for citation in citations:
                entry = {
                    "source": filename,
                    "filename": filename,
                    "page": citation["page"],
                    "text": citation["text"],
                    "relevance": citation["relevance"],
                }
                if entry not in retrieved_citations:
                    retrieved_citations.append(entry)
            logger.info(
                "pdf_search_completed",
                citation_count=len(citations),
                duration_ms=round((time.perf_counter() - search_started) * 1000, 2),
            )
            return context

        tools.append(search_pdf)
        system_prompt = load_prompt(
            "pdf_prompt.md",
            no_relevant_context=NO_RELEVANT_CONTEXT,
        )
    else:
        retrieved_citations: list[dict[str, object]] = []

    agent = create_agent(
        model=f"ollama:{settings.ollama_chat_model}",
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=memory_saver,
    )

    async def event_generator():
        thread_id_used = str(thread_id or uuid7())
        stream = agent.astream(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"configurable": {"thread_id": thread_id_used}},
            stream_mode="messages",
            version="v2",
        )
        try:
            async for chunk in stream:
                if await request.is_disconnected():
                    logger.info("agent_chat_disconnected", thread_id=thread_id_used)
                    break
                if chunk["type"] == "messages":
                    token, metadata = chunk["data"]
                    if isinstance(token, AIMessageChunk) and isinstance(token.content, str) and token.content:
                        payload = json.dumps({"text": token.content})
                        yield f"data: {payload}\n\n"
        except Exception as error:
            logger.exception(
                "agent_chat_stream_failed",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                error_type=type(error).__name__,
            )
            raise
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
        if retrieved_citations:
            yield (
                "data: "
                + json.dumps({"text": "", "citations": retrieved_citations})
                + "\n\n"
            )
        logger.info(
            "agent_chat_completed",
            has_pdf=file is not None,
            citation_count=len(retrieved_citations),
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
    })