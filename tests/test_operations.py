import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Barrier
import time
from types import SimpleNamespace

import pytest

import api
from operations import RequestBudget, TrafficControl, freshness


def test_freshness_is_relative_to_observations():
    today = date(2026, 12, 22)
    assert freshness(date(2026, 12, 21), today)["fresh"]
    assert not freshness(date(2026, 12, 20), today)["fresh"]
    assert not freshness(date(2026, 12, 23), today)["fresh"]


def test_budget_refills_per_address_and_bounds_memory():
    budget = RequestBudget(2, max_clients=2)
    assert [budget.retry_after("A", 0) for _ in range(3)] == [0, 0, 30]
    assert budget.retry_after("B", 0) == 0
    assert budget.retry_after("A", 30) == 0
    budget.retry_after("C", 31)
    assert set(budget.clients) == {"A", "C"}


def test_rate_limited_response_and_health_exemption(monkeypatch):
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "1")
    messages = []

    async def send(message):
        messages.append(message)

    async def server(scope, receive, send):
        await send({"type": "http.response.start", "status": 200})

    async def run():
        middleware = TrafficControl(server)
        for path in ("/prices", "/prices", "/health"):
            await middleware({"type": "http", "path": path, "method": "GET"}, None, send)

    asyncio.run(run())
    responses = [m for m in messages if m["type"] == "http.response.start"]
    assert [r["status"] for r in responses] == [200, 429, 200]
    assert b"retry-after" in dict(responses[1]["headers"])


def test_concurrent_cache_misses_only_compute_once():
    data = api.Dataset(api.load_prices())
    gate = Barrier(8)
    calls = []

    def compute():
        calls.append(1)
        time.sleep(.05)
        return {"ok": True}

    def fetch(_):
        gate.wait()
        return data.serialize("concurrent", compute)

    with ThreadPoolExecutor(8) as pool:
        result = list(pool.map(fetch, range(8)))
    assert len(calls) == 1
    assert len(set(result)) == 1
    assert not data.pending
    with pytest.raises(ValueError):
        data.serialize("failure", lambda: int("invalid"))
    assert data.serialize("failure", compute) == result[0]


def test_failed_refresh_changes_health_but_preserves_observation_date(monkeypatch):
    api.reload_data(api.app)
    req = SimpleNamespace(app=api.app)
    old = api.health(req)
    monkeypatch.setattr(api, "run_scraper", lambda: (_ for _ in ()).throw(RuntimeError("failure")))
    with pytest.raises(RuntimeError):
        api.refresh(api.app)
    health = api.health(req)
    assert health["last_refresh_failed"] and health["last_refresh_attempt"]
    assert health["last_refreshed"] == old["last_refreshed"]
    assert health["last_observation"] == old["last_observation"]
