"""
retry.py
--------
A small, dependency-free retry-with-exponential-backoff decorator used by
the Firestore cloud service so transient network/API errors (timeouts,
throttling, brief outages) don't turn into a failed prediction upload on
the first hiccup.

Kept intentionally minimal (no extra pip dependency like `tenacity`) --
DeepShield's retry needs are simple: retry a handful of times with
increasing delay, then give up and let the caller fall back gracefully.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Tuple, Type

logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
):
    """
    Retries the wrapped function on the given exception types, sleeping
    `backoff_seconds * 2**attempt` between tries (exponential backoff).

    Args:
        max_retries: number of *retries* after the first attempt (so
            `max_retries=3` means up to 4 total attempts).
        backoff_seconds: base delay before the first retry.
        exceptions: exception types that trigger a retry; anything else
            propagates immediately.

    Raises:
        The last exception encountered, once retries are exhausted.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    attempt += 1
                    if attempt > max_retries:
                        logger.error(
                            f"{func.__name__} failed after {attempt} attempt(s): {exc}"
                        )
                        raise
                    delay = backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        f"{func.__name__} attempt {attempt}/{max_retries} failed "
                        f"({exc}); retrying in {delay:.1f}s..."
                    )
                    if delay > 0:
                        time.sleep(delay)

        return wrapper

    return decorator
