"""Bound per-process traffic and expose market-data freshness separately from uptime."""
from collections import OrderedDict
from datetime import datetime
import logging
import math
import os
from threading import Lock
from time import monotonic
from zoneinfo import ZoneInfo

from starlette.responses import JSONResponse

IST = ZoneInfo("Asia/Kolkata")
log = logging.getLogger(__name__)


def freshness(last_observation, today=None):
    today = today or datetime.now(IST).date()
    age = (today - last_observation).days
    return {"age_days": age, "fresh": 0 <= age <= 1}


class RequestBudget:
    """Token bucket per client, using the address provided by the ASGI server."""
    def __init__(self, per_minute, max_clients=4096):
        self.capacity = per_minute
        self.max_clients = max_clients
        self.clients = OrderedDict()
        self.lock = Lock()

    def retry_after(self, address, now):
        if self.capacity <= 0:
            return 0
        with self.lock:
            balance, updated = self.clients.pop(address, (self.capacity, now))
            rate = self.capacity / 60
            balance = min(self.capacity, balance + max(0, now - updated) * rate)
            wait = math.ceil((1 - balance) / rate) if balance < 1 else 0
            self.clients[address] = (balance if wait else balance - 1, now)
            if len(self.clients) > self.max_clients:
                self.clients.popitem(last=False)
            return wait


class TrafficControl:
    def __init__(self, app):
        self.app = app
        self.public = RequestBudget(int(os.getenv("REQUESTS_PER_MINUTE", "120")))
        self.admin = RequestBudget(3)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] == "OPTIONS" or scope["path"] == "/health":
            return await self.app(scope, receive, send)
        start = monotonic()
        client = (scope.get("client") or ("unknown",))[0]
        policy = self.admin if scope["path"].startswith("/admin/") else self.public
        wait = policy.retry_after(client, start)
        if wait:
            response = JSONResponse({"detail": "Request limit reached. Please retry shortly."},
                                    status_code=429, headers={"Retry-After": str(wait)})
            return await response(scope, receive, send)

        status = 500
        async def observe(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, observe)
        finally:
            elapsed = monotonic() - start
            if status >= 500 or elapsed >= 2:
                route = getattr(scope.get("route"), "path", "unknown")
                log.warning("request route=%s status=%d elapsed_ms=%d", route, status, elapsed * 1000)
