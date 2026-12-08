# RagBot Frontend

RagBot is a document-grounded chat interface for asking questions and getting
answers from PDF documents. The React application lets users attach a PDF,
enter a question, and receive a streamed response from the RagBot API.

The frontend works with the FastAPI backend in `ragbot-backend`. The backend
extracts text from PDFs, retrieves relevant passages, and uses a local Ollama
model to generate grounded answers.

## Features

- Upload a PDF and ask questions about it
- Ask general questions through the chat endpoint
- Receive responses as server-sent event streams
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

## API configuration

Copy the example environment file and change the API URL if needed:

```bash
cp .env.example .env
```

```dotenv
VITE_API_BASE_URL=http://localhost:8000
```

The frontend sends chat requests to `POST /chat/agent`. Restart the Vite
development server after changing `.env`.

## Available scripts

```bash
npm run dev      # Start the Vite development server on port 8080
npm run build    # Type-check and create a production build
npm run lint     # Run ESLint
npm run preview  # Preview the production build
```
