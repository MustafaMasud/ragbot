# RagBot

RagBot is a document-grounded chat application. Ask questions about documents
indexed in Pinecone, or upload a PDF and chat with an agent grounded in its
contents. Answers stream to a React web interface with source citations.

## Architecture

### Pinecone chat

```mermaid
sequenceDiagram
    participant UI as React frontend
    participant API as FastAPI endpoint
    participant PC as Pinecone index
    participant Ollama as Local Ollama
    UI->>API: POST /chat/pinecone (prompt)
    API->>PC: Retrieve relevant passages
    PC-->>API: Matching passages
    API->>Ollama: Generate answer from prompt + passages
    Ollama-->>API: Stream answer tokens
    API-->>UI: SSE answer + citations
```

### PDF agent chat

```mermaid
sequenceDiagram
    participant UI as React frontend
    participant API as FastAPI endpoint
    participant Retriever as In-memory PDF retriever
    participant Agent as LangChain agent
    participant Ollama as Local Ollama
    UI->>API: POST /chat/agent (prompt + PDF + thread ID)
    API->>Retriever: Extract, chunk, embed PDF or reuse cache
    API->>Agent: Run prompt with PDF search tool
    Agent->>Retriever: Search for relevant passages
    Retriever-->>Agent: Matching passages
    Agent->>Ollama: Generate grounded answer
    Ollama-->>Agent: Stream answer tokens
    Agent-->>API: Stream answer + citations
    API-->>UI: SSE answer + citations
```

The PDF retriever uses local Ollama embeddings and an in-memory cache. Answers
from both endpoints stream to the frontend with citations.

## Run locally

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), Node.js with npm,
and [Ollama](https://ollama.com/).

1. Configure and start the backend:

   ```bash
   cd ragbot-backend
   cp .env.example .env
   # Set the required Pinecone and Ollama settings in .env.
   uv sync
   ollama pull llama3.2
   ollama pull nomic-embed-text
   uv run uvicorn ragbot_backend:app --app-dir src --reload
   ```

2. In a second terminal, start the frontend:

   ```bash
   cd ragbot-frontend
   npm install
   npm run dev
   ```

Open [http://localhost:8080](http://localhost:8080). The backend API and
interactive documentation are available at [http://localhost:8000](http://localhost:8000)
and [http://localhost:8000/docs](http://localhost:8000/docs).

For configuration options, Docker instructions, API details, and evaluation
tools, see the [backend guide](ragbot-backend/README.md) and
[frontend guide](ragbot-frontend/README.md).
