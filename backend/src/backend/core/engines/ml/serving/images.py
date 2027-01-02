"""The Dockerfiles of the built-in model servers, and the one ``server.py`` they all start.

Every image holds ``server.py``, ``serving_app.py`` (health, details, metrics and policy) and, as ``served.py``, the
module of the model's format from ``ml/runtime/`` (``served_text.py``, ``served_graph.py``, ...). They differ in what
they install: a scikit-learn image has no PyTorch.
"""

SERVER_PY = """import os
from pathlib import Path

import served
import server_metrics
import serving_app

model_dir = Path(os.environ.get("MODEL_DIR", "/app/model"))
app = served.create_app(model_dir, server_metrics)
serving_app.name_components(app, model_dir)
"""

TEXT_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch}{torch_index} \\
 && pip install transformers=={transformers} safetensors fastapi==0.* "uvicorn[standard]"==0.*
WORKDIR /app
COPY server.py served.py serving_app.py language_runtime.py server_metrics.py{extra_files} /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""

GRAPH_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch}{torch_index} \\
 && pip install numpy safetensors pillow fastapi==0.* "uvicorn[standard]"==0.*{extra_packages}
WORKDIR /app
COPY graph_runtime.py input_stats.py server.py served.py serving_app.py server_metrics.py{extra_files} /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""

ESTIMATOR_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
{system_packages}RUN pip install numpy=={numpy} scikit-learn=={sklearn} skops=={skops} fastapi==0.* "uvicorn[standard]"==0.*{extra_packages}
WORKDIR /app
COPY estimator_runtime.py graph_runtime.py input_stats.py server.py served.py serving_app.py server_metrics.py /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""

VLM_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch} torchvision=={torchvision}{torch_index} \\
 && pip install transformers=={transformers} safetensors pillow fastapi==0.* "uvicorn[standard]"==0.*
WORKDIR /app
COPY server.py served.py serving_app.py server_metrics.py vlm_runtime.py /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""

PIPELINE_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch}{torch_index} \\
 && pip install numpy safetensors fastapi==0.* "uvicorn[standard]"==0.*{extra_packages}
WORKDIR /app
COPY server.py served.py serving_app.py server_metrics.py components.json /app/
COPY code /app/code
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""
