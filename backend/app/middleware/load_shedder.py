"""Event-loop lag load-shedding middleware."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)


class EventLoopLagMonitor:
    """Measures sustained asyncio event-loop scheduling drift in a background task."""

    def __init__(
        self,
        interval_s: float = 0.1,
        max_lag_ms: float = 500.0,
        consecutive_threshold: int = 3,
    ):
        self.interval_s = interval_s
        self.max_lag_ms = max_lag_ms
        self.consecutive_threshold = consecutive_threshold
        self._current_lag_ms: float = 0.0
        self._consecutive_over = 0
        self._task: Optional[asyncio.Task] = None
        self._running = False

    @property
    def current_lag_ms(self) -> float:
        return self._current_lag_ms

    @property
    def consecutive_overloaded(self) -> int:
        return self._consecutive_over

    @property
    def is_overloaded(self) -> bool:
        return (
            self._current_lag_ms > self.max_lag_ms
            and self._consecutive_over >= self.consecutive_threshold
        )

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._consecutive_over = 0
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        self._consecutive_over = 0
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            await asyncio.sleep(self.interval_s)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self._current_lag_ms = max(0.0, elapsed_ms - self.interval_s * 1000.0)
            if self._current_lag_ms > self.max_lag_ms:
                self._consecutive_over += 1
            else:
                self._consecutive_over = 0


lag_monitor = EventLoopLagMonitor()


class EventLoopLoadShedderMiddleware(BaseHTTPMiddleware):
    """Return 503 with Retry-After when event-loop lag is sustained above threshold."""

    EXEMPT_PATHS = {"/health", "/health/ready", "/health/model", "/health/gate"}

    def __init__(self, app, monitor: EventLoopLagMonitor | None = None):
        super().__init__(app)
        self._monitor = monitor or lag_monitor

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS" or request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        if self._monitor.is_overloaded:
            logger.warning(
                "Load-shedding request due to sustained event-loop lag "
                "(%.1f ms > %.1f ms, %d consecutive): %s",
                self._monitor.current_lag_ms,
                self._monitor.max_lag_ms,
                self._monitor.consecutive_overloaded,
                request.url.path,
            )
            return JSONResponse(
                status_code=503,
                content={"detail": "Server temporarily overloaded. Please retry shortly."},
                headers={"Retry-After": "5", "X-Load-Shed": "event-loop-lag"},
            )
        return await call_next(request)
