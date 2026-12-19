# syntax=docker/dockerfile:1
# Backend API / pipeline worker image. Dependencies come from uv.lock, so the
# image matches the local development environment. TORCH_EXTRA picks the PyTorch
# build: cpu (default, small) or cu (PyPI wheels with CUDA, several GB larger).
FROM python:3.15-slim

ARG TORCH_EXTRA=cpu

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
# RUNTIME_PATH holds all runtime output (data, models, logs, settings); mount a volume there.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app/src \
    RUNTIME_PATH=/app/var

# Dependency layer first, so code changes do not reinstall packages. The cache
# mount keeps downloaded wheels between builds (it is not part of the image).
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra "$TORCH_EXTRA"

COPY config ./config
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra "$TORCH_EXTRA"

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
