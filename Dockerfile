# The chat, deployed: the API (backend/) also serves the built UI (frontend/dist), one origin.
# Build and run: docs/deploy.md

# Stage 1: build the React UI into static files
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: the API, without the indexing group (no torch: it embeds and reranks via the gateway)
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes don't reinstall them
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-group indexing --no-install-project

# Editable install, so config.PROJECT_ROOT stays /app and finds configs/ and prompts/
COPY src/ src/
COPY backend/ backend/
COPY configs/ configs/
COPY prompts/ prompts/
RUN uv sync --locked --no-dev --no-group indexing
COPY --from=frontend /frontend/dist frontend/dist

# Settings and secrets come from the environment (Cloud Run), never a .env in the image
EXPOSE 8080
# One worker: chat sessions live in memory, so every request must reach the same process
CMD ["sh", "-c", "exec uv run --no-sync uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
