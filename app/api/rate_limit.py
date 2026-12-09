"""Lightweight in-memory per-IP sliding-window rate limiter for low-RAM public deployments."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque

from fastapi import Depends, HTTPException, Request, status

from app.config import Settings, get_settings


class SlidingWindowRateLimiter:
    """In-memory per-IP 60-second sliding-window rate limiter with bounded memory pruning."""

    def __init__(self, window_seconds: float = 60.0, max_tracked_ips: int = 2048) -> None:
        self._window_seconds = window_seconds
        self._max_tracked_ips = max_tracked_ips
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def clear(self) -> None:
        """Reset all tracked request timestamps (used in tests)."""
        self._buckets.clear()

    def check(self, key: str, limit: int, now: float | None = None) -> tuple[bool, int]:
        """Record a request for `key` if under `limit`. Returns (allowed, retry_after_seconds)."""
        if limit <= 0:
            return True, 0

        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_seconds

        # Prune stale keys periodically to bound RAM on 0.5 GiB containers
        if len(self._buckets) >= self._max_tracked_ips and key not in self._buckets:
            stale = [ip for ip, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
            for ip in stale:
                del self._buckets[ip]
            if len(self._buckets) >= self._max_tracked_ips:
                oldest_ip = next(iter(self._buckets))
                del self._buckets[oldest_ip]

        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = deque()
            self._buckets[key] = bucket
        else:
            self._buckets.move_to_end(key)

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= limit:
            retry_after = max(1, math.ceil(self._window_seconds - (ts - bucket[0])))
            return False, retry_after

        bucket.append(ts)
        return True, 0


_rate_limiter = SlidingWindowRateLimiter()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    """Return process-wide rate limiter instance."""
    return _rate_limiter


def extract_client_ip(request: Request, trust_proxy_mode: str = "envoy") -> str:
    """Resolve client IP respecting the configured edge proxy trust mode.

    - `envoy` (Azure Container Apps default): prefer `X-Envoy-External-Address`, then rightmost
      `X-Forwarded-For` hop, then `request.client.host`.
    - `xff`: trust rightmost `X-Forwarded-For` hop, then `request.client.host`.
    - `none`: ignore all proxy headers and use `request.client.host` directly.
    """
    mode = (trust_proxy_mode or "envoy").lower()
    if mode == "envoy":
        envoy_ip = (request.headers.get("x-envoy-external-address") or "").strip()
        if envoy_ip:
            return envoy_ip
    if mode in ("envoy", "xff"):
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            hops = [part.strip() for part in forwarded.split(",") if part.strip()]
            if hops:
                return hops[-1]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def rate_limit_dependency(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing `RATE_LIMIT_PER_MINUTE` per IP on heavy endpoints."""
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return

    client_ip = extract_client_ip(request, settings.trust_proxy_mode)
    allowed, retry_after = _rate_limiter.check(f"heavy:{client_ip}", limit)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({limit} requests per minute). Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


async def match_rate_limit_dependency(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """Higher-headroom per-IP rate limit for offer matching & infinite scroll pagination."""
    base_limit = settings.rate_limit_per_minute
    if base_limit <= 0:
        return

    match_limit = max(30, base_limit * 4)
    client_ip = extract_client_ip(request, settings.trust_proxy_mode)
    allowed, retry_after = _rate_limiter.check(f"match:{client_ip}", match_limit)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Match rate limit exceeded ({match_limit} requests per minute). Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
