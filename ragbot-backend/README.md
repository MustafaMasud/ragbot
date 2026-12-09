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
  reciprocal rank fusion.
- `POST /chat/agent` — streams an agent response. Send `prompt` as form data
  and optionally attach a PDF in the `file` field. Supply the same optional
  `thread_id` UUID on each request to continue a conversation; start a new
  conversation with a different UUID. The PDF should be attached to each
  request that needs to search it. The backend hashes the PDF contents and
  reuses its indexed version if those contents are already cached, including
  across threads. Changed contents are indexed again. This process-local cache
  holds up to 32 documents and is cleared when the backend restarts. A chat
  thread cannot switch to a different PDF; start a new chat to upload another
  document.

PDF retrieval filters out passages below a cosine-similarity cutoff of `0.35`.
If no passages meet the cutoff, the agent replies that the PDF did not contain
relevant information. Calibrate the cutoff against representative questions
and documents.
