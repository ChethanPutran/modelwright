# syntax=docker/dockerfile:1
# Backend API / pipeline worker image. Dependencies come from uv.lock, so the
# image matches the local development environment. TORCH_EXTRA picks the PyTorch
# build: cpu (default, small) or cu (PyPI wheels with CUDA, several GB larger). ENGINE_EXTRA names an engine
# environment's extra (deepspeed); ENGINE_EXTRA=spark is the image of the spark environment (D23 §10.3,
# COMPUTE_ENVIRONMENT_IMAGES spark=<image>), the same as PLUGINS=spark.
# PLUGINS lists first-party plugins to install (polars, spark, web-text, rl, robotics, sciml, onnx, graph, 3d, timeseries, audio, video, vision, generative, llm, scrapers, hubs, labeling, datagen, cloud, distributed, mlflow, serving-pro, boosting, federated, classroom, assistant, automations; space-separated), through the backend's
# plugin-<name> extras; spark also brings a Java runtime. They come from the repository's plugins/ folder, given as a
# second build context:
#   docker build --build-arg PLUGINS="polars web-text" --build-context plugins=plugins -t <image> backend

# The first-party plugins (empty unless --build-context plugins=<repo>/plugins replaces this stage).
FROM scratch AS plugins

FROM python:3.12-slim

ARG TORCH_EXTRA=cpu
ARG ENGINE_EXTRA=""
ARG PLUGINS=""
RUN if [ "$ENGINE_EXTRA" = "spark" ] || echo " $PLUGINS " | grep -q " spark "; then \
        apt-get update && apt-get install -y --no-install-recommends default-jre-headless && \
        rm -rf /var/lib/apt/lists/*; \
    fi

# The OpenMP runtime LightGBM links (modelwright-boosting, also when it is installed from the Plugins screen).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
# RUNTIME_PATH holds all runtime output (data, models, logs, settings); mount a volume there.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app/src \
    RUNTIME_PATH=/app/var

# The uv sync options (PyTorch build, engine extra, plugin extras); it fails for a plugin whose sources are missing.
COPY docker/sync-options.sh /usr/local/bin/sync-options

# Dependency layer first, so code changes do not reinstall packages. The cache
# mount keeps downloaded wheels between builds (it is not part of the image).
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=bind,from=plugins,target=/plugins,rw --mount=type=cache,target=/root/.cache/uv \
    options=$(sync-options) && uv sync --frozen --no-dev --no-install-project $options

COPY config ./config
COPY src ./src
# The plugins' own source code (small), so an admin can install one from the Plugins screen of a running server.
COPY --from=plugins / /plugins
RUN --mount=type=bind,from=plugins,target=/plugins,rw --mount=type=cache,target=/root/.cache/uv \
    options=$(sync-options) && uv sync --frozen --no-dev $options

# The commit the image was built from, recorded as each run's code version (an image has no .git). Last, so a new
# commit does not invalidate the layers above. CI passes it: --build-arg BUILD_COMMIT=<sha>.
ARG BUILD_COMMIT=""
ENV PATH="/app/.venv/bin:$PATH" \
    BUILD_COMMIT=$BUILD_COMMIT
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
