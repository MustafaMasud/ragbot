# RagBot Frontend

RagBot is a document-grounded chat interface for asking questions and getting
answers from PDF documents. The React application lets users attach a PDF,
enter a question, and receive a streamed response from the RagBot API.

The frontend works with the FastAPI backend in `ragbot-backend`. The backend
extracts text from PDFs, retrieves relevant passages, and uses a local Ollama
model to generate grounded answers.

## Features

- Ask questions about existing indexed documents with Pinecone
- Upload a PDF and ask questions about it with Agent
- Receive responses as server-sent event streams
- View retrieved source chunks from each response in a source-text panel
- Suggested prompts and a responsive chat interface
- PDF validation for the `.pdf` file extension

## Requirements

- Node.js and npm
- The RagBot backend running locally
- Ollama with the models used by the backend

See `../ragbot-backend/README.md` for backend setup and Ollama model details.

## Start the application

From the repository root, start the backend:

```bash
cd ragbot-backend
uv sync
ollama pull llama3.2
ollama pull nomic-embed-text
uv run uvicorn ragbot_backend:app --app-dir src --reload
```

In a second terminal, start the frontend:

```bash
cd ragbot-frontend
npm install
npm run dev
```

Open `http://localhost:8080`. The API is expected at `http://localhost:8000`.

## Run with Docker

From this directory, build and run the production frontend with Compose:

```bash
docker compose up --build
```

Open `http://localhost:8080`. Stop the service with `Ctrl+C`, or run
`docker compose down` in another terminal. The API URL is set at image build
time; override the default (`http://localhost:8000`) when building for another
environment:

```bash
VITE_API_BASE_URL=https://api.example.com docker compose up --build
```

Because the API URL is used by the browser, it must be reachable from the
browser, not just from the frontend container.

## API configuration

Copy the example environment file and change the API URL if needed:

```bash
cp .env.example .env
```

```dotenv
VITE_API_BASE_URL=http://localhost:8000
```

For Docker builds, use the `VITE_API_BASE_URL` build argument shown above;
`.env` files are intentionally excluded from the Docker build context.

Choose Pinecone to search documents already indexed by the backend, or Agent to
ask questions about an uploaded PDF. Agent mode requires a PDF for every
question; switching modes prompts for confirmation and starts a new chat,
clearing messages and any attached PDF. The frontend sends requests to
`POST /chat/pinecone` or `POST /chat/agent` based on the selected mode. Restart
the Vite development server after changing `.env`.

## Available scripts

```bash
npm run dev      # Start the Vite development server on port 8080
npm run build    # Type-check and create a production build
npm run lint     # Run ESLint
npm run preview  # Preview the production build
```
