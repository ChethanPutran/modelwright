"""Retry strategies (fixed, exponential, linear) and the handler that re-runs a failing call."""

import asyncio
import inspect
import logging
import sys
from collections.abc import Callable
from typing import Any, TypeVar

from .base import BaseRetryStrategy, RetryStrategy

logger = logging.getLogger(__name__)

T = TypeVar('T')

# Failures a retry cannot fix, and that a retry in the same process makes worse: after a CUDA error the CUDA context
# of the process is unusable (the retry then fails with "illegal memory access" and hides the real cause), and
# after an out-of-memory the same step asks for the same memory again.
_RESOURCE_ERROR_NAMES = frozenset({"OutOfMemoryError", "MemoryError", "AcceleratorError"})
_RESOURCE_ERROR_MARKERS = ("CUDA out of memory", "CUDA error", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_")
_MAX_CAUSE_DEPTH = 8


def is_resource_failure(exception: BaseException) -> bool:
    """True for a GPU/host out-of-memory or CUDA error, looking through ``__cause__``/``__context__`` chains."""
    seen = 0
    current: BaseException | None = exception
    while current is not None and seen < _MAX_CAUSE_DEPTH:
        if type(current).__name__ in _RESOURCE_ERROR_NAMES:
            return True
        if any(marker in str(current) for marker in _RESOURCE_ERROR_MARKERS):
            return True
        current = current.__cause__ or current.__context__
        seen += 1
    return False


def _release_gpu_cache() -> None:
    """Give cached GPU blocks back after a failure (only when torch is already loaded in this process)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # the context may be unusable after a CUDA error; the original failure is what matters
        logger.warning("Could not release the GPU cache after a resource failure", exc_info=True)

class FixedRetryStrategy(BaseRetryStrategy):
    """Fixed delay between retries"""
    
    def calculate_delay(self, attempt: int, config: dict[str, Any]) -> float:
        delay: float = config.get("delay", 5.0)
        return delay

class ExponentialRetryStrategy(BaseRetryStrategy):
    """Exponential backoff with optional jitter"""
    
    def calculate_delay(self, attempt: int, config: dict[str, Any]) -> float:
        base_delay: float = config.get("base_delay", 1.0)
        max_delay: float = config.get("max_delay", 60.0)
        multiplier: float = config.get("multiplier", 2.0)
        jitter = config.get("jitter", True)
        
        delay = min(base_delay * (multiplier ** attempt), max_delay)
        
        if jitter:
            import random
            delay = delay * (0.5 + random.random())
        
        return delay

class LinearRetryStrategy(BaseRetryStrategy):
    """Linear increase in delay"""
    
    def calculate_delay(self, attempt: int, config: dict[str, Any]) -> float:
        base_delay: float = config.get("base_delay", 1.0)
        increment: float = config.get("increment", 1.0)
        max_delay: float = config.get("max_delay", 30.0)
        
        delay = base_delay + (increment * attempt)
        return min(delay, max_delay)
    

class RetryHandler:
    """Handles retry logic with configurable strategies (Strategy pattern)"""
    
    def __init__(self) -> None:
        self._strategies = {
            RetryStrategy.FIXED: FixedRetryStrategy(),
            RetryStrategy.EXPONENTIAL: ExponentialRetryStrategy(),
            RetryStrategy.LINEAR: LinearRetryStrategy()
        }
    
    async def execute_with_retry(
        self,
        func: Callable[..., T],
        args: tuple[Any, ...],
        kwargs: dict[str, Any] | None = None,
        retry_config: dict[str, Any] | None = None,
        should_retry: Callable[[], bool] = lambda: True,
    ) -> T:
        """Execute function with retry logic; ``should_retry()`` False ends it at the first failure (a step that was
        stopped or preempted ended on purpose and must not start again here)."""
        
        kwargs = kwargs or {}
        retry_config = retry_config or {}
        
        max_retries = retry_config.get("max_retries", 3)
        strategy_name = retry_config.get("strategy", RetryStrategy.EXPONENTIAL)
        retryable_exceptions = retry_config.get("retryable_exceptions", [Exception])
        
        strategy: BaseRetryStrategy = self._strategies.get(strategy_name, self._strategies[RetryStrategy.EXPONENTIAL])
        
        last_exception = None
        for attempt in range(max_retries + 1):
            try:
                if attempt > 0:
                    logger.info(f"Retry attempt {attempt} for {func.__name__}")
                
                result = await func(*args, **kwargs) if inspect.iscoroutinefunction(func) else func(*args, **kwargs)
                
                if attempt > 0:
                    logger.info(f"Success on retry attempt {attempt} for {func.__name__}")
                
                return result
                
            except Exception as e:
                last_exception = e
                
                if is_resource_failure(e):
                    _release_gpu_cache()
                    logger.error("Not retrying %s after a memory/CUDA failure: %s", func.__name__, e)
                    raise

                # Check if exception is retryable
                if not self._is_retryable_exception(e, retryable_exceptions):
                    logger.error(f"Non-retryable exception: {e}")
                    raise
                if not should_retry():
                    logger.info("Not retrying %s: it was stopped (%s)", func.__name__, e)
                    raise
                
                if attempt >= max_retries:
                    logger.error(f"Max retries ({max_retries}) exceeded for {func.__name__}")
                    break
                
                # Calculate delay
                delay = strategy.calculate_delay(attempt, retry_config)
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s")
                
                await asyncio.sleep(delay)
        
        if last_exception:
            raise last_exception
        # Only reachable when the loop never ran.
        raise ValueError(f"max_retries must be 0 or more, got {max_retries}")
        
    
    def _is_retryable_exception(self, exception: Exception, retryable_exceptions: list[type]) -> bool:
        """Check if exception is retryable"""
        for exc_type in retryable_exceptions:
            if isinstance(exception, exc_type):
                return True
        return False
