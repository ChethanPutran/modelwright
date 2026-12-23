# syntax=docker/dockerfile:1
# Backend API / pipeline worker image. Dependencies come from uv.lock, so the
# image matches the local development environment. TORCH_EXTRA picks the PyTorch
# build: cpu (default, small) or cu (PyPI wheels with CUDA, several GB larger). ENGINE_EXTRA names an engine
# environment's extra (deepspeed), except ENGINE_EXTRA=spark: the image of the spark environment, with a Java runtime
# and the modelwright-spark plugin (which brings PySpark; D23 §10.3, COMPUTE_ENVIRONMENT_IMAGES spark=<image>). The
# plugin comes from the repository's plugins/ folder, given as a second build context:
#   docker build --build-arg ENGINE_EXTRA=spark --build-context plugins=../plugins -t <image> backend

# The first-party plugins (empty unless --build-context plugins=<repo>/plugins replaces this stage).
FROM scratch AS plugins

FROM python:3.12-slim

ARG TORCH_EXTRA=cpu
ARG ENGINE_EXTRA=""
RUN if [ "$ENGINE_EXTRA" = "spark" ]; then \
        apt-get update && apt-get install -y --no-install-recommends default-jre-headless && \
        rm -rf /var/lib/apt/lists/*; \
    fi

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
    EXTRA=$([ -n "$ENGINE_EXTRA" ] && [ "$ENGINE_EXTRA" != spark ] && echo "--extra $ENGINE_EXTRA"); \
    uv sync --frozen --no-dev --no-install-project --extra "$TORCH_EXTRA" $EXTRA

COPY config ./config
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    EXTRA=$([ -n "$ENGINE_EXTRA" ] && [ "$ENGINE_EXTRA" != spark ] && echo "--extra $ENGINE_EXTRA"); \
    uv sync --frozen --no-dev --extra "$TORCH_EXTRA" $EXTRA
# The spark environment: the Spark plugin (with PySpark) on top of the locked environment.
RUN --mount=type=bind,from=plugins,target=/plugins,rw --mount=type=cache,target=/root/.cache/uv \
    if [ "$ENGINE_EXTRA" = "spark" ]; then \
        test -f /plugins/modelwright-spark/pyproject.toml || \
            { echo "ENGINE_EXTRA=spark needs --build-context plugins=<repo>/plugins" >&2; exit 1; }; \
        uv pip install --python /app/.venv/bin/python /plugins/modelwright-spark; \
    fi

# The commit the image was built from, recorded as each run's code version (an image has no .git). Last, so a new
# commit does not invalidate the layers above. CI passes it: --build-arg BUILD_COMMIT=<sha>.
ARG BUILD_COMMIT=""
ENV PATH="/app/.venv/bin:$PATH" \
    BUILD_COMMIT=$BUILD_COMMIT
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
