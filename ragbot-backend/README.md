# RagBot backend

The backend is a FastAPI service for streaming chat responses from a local Ollama
model and answering questions about uploaded PDFs. PDF retrieval combines text
search and embedding similarity. It only supports PDFs with selectable text;
scanned PDFs require OCR.

## Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally

## Set up

From the repository root, enter the backend directory and install the project
dependencies:

```bash
cd ragbot-backend
uv sync
```

`uv sync` creates `.venv` if needed, installs the dependencies declared in
`pyproject.toml`, and uses `uv.lock` to keep installations reproducible. To
require the lockfile to be up to date (for example, in CI), use:

```bash
uv sync --locked
```

Copy `.env.example` to `.env` and set `PINECONE_API_KEY`. Runtime model,
Pinecone, and PDF retrieval settings are loaded from `.env`; environment
variables already set by the deployment take precedence.

Set `LOG_LEVEL` to control application logging (default `INFO`). Structured JSON
logs are written to stdout, including request IDs and privacy-safe request,
retrieval, cache, and evaluation lifecycle fields. Logs do not include prompts,
answers, document passages, or credentials.

`PINECONE_MIN_SEMANTIC_SCORE` sets the minimum score for a Pinecone semantic
match (default `0.60`). Results below the threshold, or without a semantic
score, are excluded before text and semantic rankings are fused; citations are
sent only for the remaining retrieved passages. Tune this value against your
index and representative queries.

Download the Ollama models used for chat and PDF embeddings:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Start the API:

```bash
uv run uvicorn ragbot_backend:app --app-dir src --reload
```

The service is available at `http://localhost:8000`; interactive API
documentation is at `http://localhost:8000/docs`.

System prompts are stored as Markdown files in `prompts/` and loaded by the
backend at runtime. The Pinecone and uploaded-PDF prompts require direct,
complete answers with source citations and grounded fallback behavior.

## Run with Docker

Docker Compose builds and runs the backend container. Ollama remains a separate
service and must be reachable from Docker. Copy `.env.example` to `.env`, fill
in the required settings, then download the models on the machine running
Ollama:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
docker compose up --build
```

Compose publishes the API on `http://localhost:8000` and defaults
`OLLAMA_HOST` to `http://host.docker.internal:11434`. Set `OLLAMA_HOST` in
`.env` to override that address. Ensure Ollama accepts connections from Docker;
the service must listen on an address reachable via that host and port.
Stop the container with `docker compose down`.

## Dependencies with uv

`pyproject.toml` is the source of truth for Python dependencies, and `uv.lock`
records the resolved versions. Use `uv add` rather than manually editing these
files so both stay in sync.

Add a runtime dependency:

```bash
uv add package-name
```

Add a development-only dependency:

```bash
uv add --dev package-name
```

You can specify a version constraint, for example:

```bash
uv add "package-name>=1.2,<2"
```

Remove a dependency or upgrade one package:

```bash
uv remove package-name
uv lock --upgrade-package package-name
```

After changing dependencies, `uv sync` installs the updated environment.
`uv lock` refreshes the lockfile, and `uv lock --upgrade` upgrades all packages
within the constraints in `pyproject.toml`.

## API

- `GET /` — health check.
- `POST /chat/pinecone` — streams an answer grounded in the configured Pinecone
  index. Send `prompt` as form data. The endpoint searches the configured text
  field with full-text and dense scoring, then combines both ranked lists with
  reciprocal rank fusion. The stream includes a final `citations` payload with
  the Pinecone document ID, a `filename` resolved from indexed metadata, any
  available source/page metadata, and the matched passage in `text`. The
  filename is selected from `filename`, `source`, `title`, then `name`; it is
  an empty string if none of those metadata fields are available. No citation
  payload is emitted when retrieval returns no passages.
- `POST /chat/agent` — streams an agent response. Send `prompt` as form data
  and optionally attach a PDF in the `file` field. Supply the same optional
  `thread_id` UUID on each request to continue a conversation; start a new
  conversation with a different UUID. The PDF should be attached to each
  request that needs to search it. The backend hashes the PDF contents and
  reuses its indexed version if those contents are already cached, including
  across threads. Changed contents are indexed again. This process-local cache
  holds up to 32 documents and is cleared when the backend restarts. A chat
  thread cannot switch to a different PDF; start a new chat to upload another
  document. PDF answers include a final `citations` payload with the uploaded
  filename in both `source` and `filename`, matched page, relevance score, and
  passage text in `text`. No citation payload is emitted when retrieval finds
  no matching passages.

PDF retrieval filters out passages below a cosine-similarity cutoff of `0.35`.
If no passages meet the cutoff, the agent replies that the PDF did not contain
relevant information. Calibrate the cutoff against representative questions
and documents.

## Offline response evaluation

The offline LLM judge evaluates completed responses from both chat endpoints;
it does not add latency to live requests or alter their answers. It scores
groundedness, relevance, answer correctness, instruction following, reasoning
quality, and citation support on a 1-5 scale. Each case passes only when every
criterion meets its configured `minimum_score` (default `4`).

Set `OLLAMA_JUDGE_MODEL` in `.env` to the model you want to use for judging
(configured independently from `OLLAMA_CHAT_MODEL`), and make sure it is
available to Ollama:

```bash
ollama pull llama3.2
```

Copy and customize the example cases with questions and expected behavior for
your own indexed corpus and PDF:

```bash
cp evaluations/cases.example.json evaluations/cases.json
```

The `pdf_path` is relative to the case file. Start the backend, then run:

```bash
uv run ragbot-evaluate \
  --cases evaluations/cases.json \
  --backend-url http://localhost:8000 \
  --output evaluation-results.json
```

The command exits with status `1` if any case misses its score threshold. The
JSON report contains scores and judge rationales, not the full answer or
retrieved passages. The judge receives each prompt, expected behavior, answer,
context, and citations, so use a local Ollama instance for sensitive material.
LLM-judge scores are estimates, not ground truth; calibrate expectations and
thresholds with human-reviewed examples.
