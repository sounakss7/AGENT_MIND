"""
backend/rate_limiter.py
-----------------------
Sliding-window API rate limiter per authenticated user (or IP fallback).
Uses Redis sorted sets when REDIS_URL is configured and reachable; falls back
cleanly to a thread-safe in-memory sliding window for local dev / CI.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int = 30, window_seconds: int = 60, redis_url: str = ""):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.redis_url = redis_url
        self._lock = threading.Lock()
        self._memory_windows: Dict[str, Deque[float]] = defaultdict(deque)
        self._redis_client = None

        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
                client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis_client is not None else "in_memory"

    def ping(self) -> bool:
        if self._redis_client is None:
            return False
        try:
            return bool(self._redis_client.ping())
        except Exception:
            return False

    def check(self, key: str) -> Tuple[bool, int, int]:
        """Returns (allowed, remaining, retry_after_seconds)."""
        now = time.time()
        if self._redis_client is not None:
            try:
                rkey = f"rl:{key}"
                cutoff = now - self.window_seconds
                pipe = self._redis_client.pipeline()
                pipe.zremrangebyscore(rkey, 0, cutoff)
                pipe.zcard(rkey)
                _, current_count = pipe.execute()
                if current_count >= self.max_requests:
                    oldest = self._redis_client.zrange(rkey, 0, 0, withscores=True)
                    retry_after = max(1, int(self.window_seconds - (now - oldest[0][1]))) if oldest else self.window_seconds
                    return False, 0, retry_after
                member = f"{now}:{id(pipe)}"
                pipe = self._redis_client.pipeline()
                pipe.zadd(rkey, {member: now})
                pipe.expire(rkey, self.window_seconds + 1)
                pipe.execute()
                return True, max(0, self.max_requests - (current_count + 1)), 0
            except Exception:
                pass  # Graceful fallback to local limiter if Redis drops mid-request

        with self._lock:
            q = self._memory_windows[key]
            cutoff = now - self.window_seconds
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return False, 0, retry_after
            q.append(now)
            return True, max(0, self.max_requests - len(q)), 0


def enforce_rate_limit(request: Request, key_suffix: Optional[str] = None) -> None:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_ip = request.client.host if request.client else "unknown"
    key = key_suffix or f"ip:{client_ip}"
    allowed, _remaining, retry_after = limiter.check(key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({limiter.max_requests} requests per {limiter.window_seconds}s). Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
