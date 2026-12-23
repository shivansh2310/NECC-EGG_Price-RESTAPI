from datetime import date
from types import SimpleNamespace

import pytest

import monitor


def test_monitor_ignores_estimates_and_prevailing_quotes(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("date,category,market,price,price_filled\n"
                    "2026-12-18,NECC,A,500,500\n"
                    "2026-12-22,NECC,A,NA,500\n"
                    "2026-12-22,PREVAILING,B,450,450\n")
    with pytest.raises(ValueError, match="stale"):
        monitor.check(path, today=date(2026, 12, 22))


def test_monitor_rejects_desynchronized_deployment(monkeypatch, tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("date,category,market,price\n2026-12-22,NECC,A,500\n")
    health = {"status": "ok", "fresh": True, "last_observation": "2026-12-22", "version": "2.0"}
    report = {"latest": {"date": "2026-12-21"}, "snapshot": [{}]}

    def get(url, **kwargs):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: health if url.endswith("/health") else report)

    monkeypatch.setattr(monitor.requests, "get", get)
    today = date(2026, 12, 22)
    with pytest.raises(ValueError, match="disagree"):
        monitor.check(path, "http://local", today)
    report["latest"]["date"] = today.isoformat()
    monitor.check(path, "http://local", today)
    health["last_refresh_failed"] = True
    with pytest.raises(ValueError, match="failed refresh"):
        monitor.check(path, "http://local", today)
