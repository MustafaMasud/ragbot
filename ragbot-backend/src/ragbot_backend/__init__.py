import json
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from ollama import AsyncClient
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.utils.uuid import uuid7

from ragbot_backend.services.retrieval import NO_RELEVANT_CONTEXT, PDFRetriever

app = FastAPI()
memory_saver = InMemorySaver()
PDF_RETRIEVER_CACHE_LIMIT = 32
pdf_retriever_cache: OrderedDict[str, PDFRetriever] = OrderedDict()
thread_pdf_hashes: dict[UUID, str] = {}
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check endpoint
@app.get("/")
def health():
    return {"message": "OK"}

@app.post("/chat")
async def stream_chat(prompt: str = Form(...)):
    agent = create_agent(
        model="llama3.2",
        system_prompt="You are a helpful assistant."   ,
    )
    async def event_generator():
        client = AsyncClient()
        stream = await client.chat(
            model="llama3.2",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            stream=True,
        )
        async for chunk in stream:
            content = chunk.message.content
            if content:
                # Format as Server-Sent Events (SSE)
                yield f"data: {json.dumps({'text': content})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/chat/agent")
async def stream_agent_chat(
    request: Request,
    prompt: str = Form(...),
    file: UploadFile | None = File(default=None),
    thread_id: UUID | None = Form(default=None),
):
    tools = []
    system_prompt = "You are a helpful assistant."

    if file is not None:
        if Path(file.filename or "").suffix.lower() != ".pdf":
            raise HTTPException(status_code=415, detail="Only PDF files are supported.")

        pdf_bytes = await file.read()
        pdf_hash = sha256(pdf_bytes).hexdigest()
        if thread_id is not None:
            existing_pdf_hash = thread_pdf_hashes.get(thread_id)
            if existing_pdf_hash is not None and existing_pdf_hash != pdf_hash:
                raise HTTPException(
                    status_code=409,
                    detail="This chat already has a different PDF. Start a new chat to upload another document.",
                )

        cached = pdf_retriever_cache.get(pdf_hash)

        if cached is not None:
            retriever = cached
            pdf_retriever_cache.move_to_end(pdf_hash)
        else:
            try:
                retriever = await PDFRetriever.from_pdf(pdf_bytes)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error

            pdf_retriever_cache[pdf_hash] = retriever
            pdf_retriever_cache.move_to_end(pdf_hash)
            if len(pdf_retriever_cache) > PDF_RETRIEVER_CACHE_LIMIT:
                pdf_retriever_cache.popitem(last=False)

        if thread_id is not None:
            thread_pdf_hashes[thread_id] = pdf_hash

        @tool
        async def search_pdf(query: str) -> str:
            """Find the most relevant passages in the uploaded PDF for a query."""
            return await retriever.search(query)

        tools.append(search_pdf)
        system_prompt = (
            "You are a helpful assistant answering questions about an uploaded PDF. "
            "Always use the search_pdf tool before answering. Only answer using "
            "information supported by its passages. If the tool returns "
            f"{NO_RELEVANT_CONTEXT!r}, reply with that exact message and do not "
            "answer from general knowledge."
        )

    agent = create_agent(
        model="ollama:llama3.2",
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=memory_saver,
    )

    async def event_generator():
        stream = agent.astream(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"configurable": {"thread_id": str(thread_id or uuid7())}},
            stream_mode="messages",
            version="v2",
        )
        try:
            async for chunk in stream:
                if await request.is_disconnected():
                    break
                if chunk["type"] == "messages":
                    token, metadata = chunk["data"]
                    if isinstance(token, AIMessageChunk) and isinstance(token.content, str) and token.content:
                        payload = json.dumps({"text": token.content})
                        yield f"data: {payload}\n\n"
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
    })