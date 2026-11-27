"""Lightweight in-memory sliding-window rate limiter for API endpoints."""

from __future__ import annotations

import os
import time
from collections import deque
from threading import Lock

from fastapi import Request

DEFAULT_RATE_LIMIT_REQUESTS = 15
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60


class RateLimitExceeded(Exception):
    """Raised when a client exceeds the configured request rate limit."""

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("Too many verification requests. Please wait a moment and try again.")
        self.retry_after_seconds = max(1, retry_after_seconds)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-key sliding-window rate limiter."""

    def __init__(
        self,
        *,
        max_requests: int = DEFAULT_RATE_LIMIT_REQUESTS,
        window_seconds: int = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
        max_clients: int = 2048,
    ) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self.max_clients = max(64, max_clients)
        self._lock = Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, key: str, *, now: float | None = None) -> None:
        """Record a request for ``key`` or raise ``RateLimitExceeded``."""
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds

        with self._lock:
            self._prune_stale(cutoff)
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self.max_clients:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = int(max(1.0, (bucket[0] + self.window_seconds) - current + 0.999))
                raise RateLimitExceeded(retry_after)

            bucket.append(current)

    def clear(self) -> None:
        """Clear all tracked client buckets (useful in tests)."""
        with self._lock:
            self._buckets.clear()

    def _prune_stale(self, cutoff: float) -> None:
        stale_keys = [
            client_key
            for client_key, entries in self._buckets.items()
            if not entries or entries[-1] <= cutoff
        ]
        for client_key in stale_keys:
            self._buckets.pop(client_key, None)


def rate_limit_config_from_env() -> tuple[int, int]:
    """Read rate limit settings from environment variables safely."""
    try:
        max_requests = max(
            1,
            int(os.getenv("TAMARAW_RATE_LIMIT_REQUESTS", str(DEFAULT_RATE_LIMIT_REQUESTS))),
        )
    except ValueError:
        max_requests = DEFAULT_RATE_LIMIT_REQUESTS

    try:
        window_seconds = max(
            1,
            int(os.getenv("TAMARAW_RATE_LIMIT_WINDOW_SECONDS", str(DEFAULT_RATE_LIMIT_WINDOW_SECONDS))),
        )
    except ValueError:
        window_seconds = DEFAULT_RATE_LIMIT_WINDOW_SECONDS

    return max_requests, window_seconds


def client_identifier(request: Request) -> str:
    """Resolve client IP, trusting X-Forwarded-For only when explicitly configured."""
    if os.getenv("TAMARAW_TRUST_PROXY") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        first_hop = forwarded.split(",", 1)[0].strip()
        if first_hop:
            return first_hop[:64]

    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"
