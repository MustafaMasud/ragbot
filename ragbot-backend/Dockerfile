FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY prompts ./prompts
RUN uv sync --locked --no-dev

EXPOSE 8000

USER 10001:10001

CMD ["uvicorn", "ragbot_backend:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
