"""Shared test setup.

The tests never touch the developer's runtime folder: before any backend module reads its settings, ``RUNTIME_PATH``
points at a temporary folder (run history, datasets, models, logs and keys all live under it) and is removed when the
test process ends. A value already set in the environment (CI choosing its own database, ISS-0189) is kept.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

# The tests train tiny models. With every core's worth of OpenMP threads on a busy shared machine (load above the core
# count) the threads spin waiting for each other and a training test stalls for minutes (ISS-0516); a few threads are
# plenty. Set before torch is imported; a value already in the environment is kept, and the DDP tests' subprocesses
# inherit it.
_WORKERS = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
_TEST_THREADS = str(max(1, min(4, (os.cpu_count() or 1) // _WORKERS)))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, _TEST_THREADS)

if "RUNTIME_PATH" not in os.environ:
    _runtime = Path(tempfile.mkdtemp(prefix="modelwright-tests-"))
    os.environ["RUNTIME_PATH"] = str(_runtime)
    atexit.register(shutil.rmtree, _runtime, ignore_errors=True)

# With pytest-xdist (``-n``) each worker process has its own runtime folder and its own Redis database (15, 14, ...;
# never 0, which a developer's server may use), so tests that clear them do not disturb each other.
_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _worker:
    _own = Path(os.environ["RUNTIME_PATH"]) / _worker
    _own.mkdir(parents=True, exist_ok=True)
    os.environ["RUNTIME_PATH"] = str(_own)
    _server = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15").rsplit("/", 1)[0]
    os.environ["REDIS_TEST_URL"] = f"{_server}/{15 - int(_worker.removeprefix('gw')) % 15}"

import asyncio
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def event_loop():
    """Create event loop for async tests"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()

@pytest.fixture
async def mock_redis():
    """Create mock Redis client"""
    mock = AsyncMock()
    mock.get = AsyncMock(return_value=None)
    mock.setex = AsyncMock(return_value=True)
    mock.delete = AsyncMock(return_value=True)
    return mock

@pytest.fixture
def sample_pipeline_data():
    """Sample pipeline data for testing"""
    return {
        "name": "test_pipeline",
        "description": "A test pipeline",
        "nodes": {
            "node1": {
                "name": "Data Ingestion",
                "type": "data_ingestion",
                "config": {
                    "parameters": {"source": "huggingface", "dataset": "test"},
                    "resources": {"cpu": 1, "memory_gb": 2},
                    "retry_policy": {"max_retries": 3}
                }
            },
            "node2": {
                "name": "Data Processing",
                "type": "data_processing",
                "config": {
                    "parameters": {"clean_text": True},
                    "resources": {"cpu": 2, "memory_gb": 4},
                    "retry_policy": {"max_retries": 2}
                }
            },
            "node3": {
                "name": "Model Training",
                "type": "model_training",
                "config": {
                    "parameters": {"model": "bert-base", "epochs": 3},
                    "resources": {"cpu": 4, "memory_gb": 8, "gpu": 1},
                    "retry_policy": {"max_retries": 1}
                }
            }
        },
        "edges": [
            {"source": "node1", "target": "node2"},
            {"source": "node2", "target": "node3"}
        ]
    }