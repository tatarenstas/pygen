"""Retry with exponential backoff and per-call timeouts."""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable, TypeVar

T = TypeVar("T")


class TransientError(Exception):
    """A failure worth retrying: rate limit, 5xx, network hiccup, timeout."""


class NodeTimeout(TransientError):
    """The call did not finish within its time limit."""


def call_with_timeout(fn: Callable[[], T], timeout: float | None) -> T:
    """Run fn; raise NodeTimeout if it takes longer than `timeout` seconds.

    The worker thread cannot be killed, so a timed-out call keeps running in the
    background. That is acceptable for I/O-bound model calls; CPU-heavy nodes
    should stay fast or not set a timeout.
    """
    if timeout is None:
        return fn()
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout as exc:
        raise NodeTimeout(f"timed out after {timeout:.1f}s") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def with_retry(
    fn: Callable[[], T],
    attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    on_retry: Callable[[int, Exception], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn, retrying only TransientError with exponential backoff + jitter.

    Any other exception is a bug or a bad input: retrying would only waste time
    and money, so it is raised immediately.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except TransientError as exc:
            if attempt == attempts:
                raise
            if on_retry:
                on_retry(attempt, exc)
            delay = min(max_delay, base_delay * 2 ** (attempt - 1))
            sleep(delay * random.uniform(0.5, 1.0))
    raise AssertionError("unreachable")
