"""A memory or CUDA failure is raised at once with its own message, never retried (ISS-0354)."""

import pytest

from backend.core.pipeline.engine.retry_handler import RetryHandler, is_resource_failure

FAST = {"max_retries": 3, "strategy": "fixed", "delay": 0}


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.OutOfMemoryError (matched by name, so the handler need not import torch)."""


def _counting(exc: BaseException):
    calls = {"n": 0}

    def run() -> None:
        calls["n"] += 1
        raise exc

    return run, calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        MemoryError(),
    ],
)
async def test_resource_failures_are_not_retried(exc: BaseException) -> None:
    run, calls = _counting(exc)
    with pytest.raises(type(exc)):
        await RetryHandler().execute_with_retry(run, (), retry_config=FAST)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_wrapped_cuda_failure_is_not_retried() -> None:
    def run() -> None:
        try:
            raise RuntimeError("CUDA error: device-side assert triggered")
        except RuntimeError as inner:
            raise ValueError("training step failed") from inner

    calls = {"n": 0}

    def counted() -> None:
        calls["n"] += 1
        run()

    with pytest.raises(ValueError, match="training step failed"):
        await RetryHandler().execute_with_retry(counted, (), retry_config=FAST)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_other_failures_still_retry() -> None:
    run, calls = _counting(ConnectionError("flaky"))
    with pytest.raises(ConnectionError):
        await RetryHandler().execute_with_retry(run, (), retry_config=FAST)
    assert calls["n"] == 4


def test_is_resource_failure_ignores_plain_errors() -> None:
    assert not is_resource_failure(ValueError("bad config"))
