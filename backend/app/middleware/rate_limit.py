"""In-memory sliding-window rate limiter (ASGI middleware)."""

import logging
import time
from collections import OrderedDict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

_DEFAULT_TRUSTED_PROXIES = frozenset({"127.0.0.1", "::1"})


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limiter per client IP with LRU-bounded bucket storage."""

    EXEMPT_PATHS = {"/health", "/health/ready"}

    def __init__(
        self,
        app,
        requests_per_minute: int = 60,
        max_tracked_ips: int = 10000,
        trusted_proxies: set[str] | frozenset[str] | None = None,
    ):
        super().__init__(app)
        self.rpm = requests_per_minute
        self.max_tracked_ips = max_tracked_ips
        self.trusted_proxies = (
            _DEFAULT_TRUSTED_PROXIES if trusted_proxies is None else frozenset(trusted_proxies)
        )
        self._buckets: OrderedDict[str, list[float]] = OrderedDict()
        self._last_sweep = time.time()

    def _get_client_ip(self, request: Request) -> str:
        peer = request.client.host if request.client else "unknown"
        if peer in self.trusted_proxies:
            forwarded = request.headers.get("x-forwarded-for")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return peer

    def _cleanup(self, key: str, now: float) -> None:
        existing = self._buckets.get(key)
        if existing is not None:
            bucket = [t for t in existing if now - t < 60]
            if bucket:
                self._buckets[key] = bucket
                self._buckets.move_to_end(key)
            else:
                self._buckets.pop(key, None)

        if len(self._buckets) > self.max_tracked_ips or now - self._last_sweep >= 60:
            self._last_sweep = now
            stale = [ip for ip, ts in self._buckets.items() if not ts or now - ts[-1] >= 60]
            for ip in stale:
                self._buckets.pop(ip, None)
            while len(self._buckets) > self.max_tracked_ips:
                self._buckets.popitem(last=False)

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        now = time.time()
        client_ip = self._get_client_ip(request)
        self._cleanup(client_ip, now)

        if len(self._buckets.get(client_ip, ())) >= self.rpm:
            logger.warning(
                "Rate limit exceeded",
                extra={"client_ip": client_ip, "rpm": self.rpm},
            )
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again later."},
                headers={"Retry-After": "60"},
            )

        bucket = self._buckets.get(client_ip)
        if bucket is None:
            if len(self._buckets) >= self.max_tracked_ips:
                self._buckets.popitem(last=False)
            bucket = []
            self._buckets[client_ip] = bucket
        bucket.append(now)
        self._buckets.move_to_end(client_ip)

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.rpm)
        response.headers["X-RateLimit-Remaining"] = str(
            max(0, self.rpm - len(self._buckets.get(client_ip, ())))
        )
        return response
