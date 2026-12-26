import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from starlette.requests import Request

import api


@pytest.fixture(scope="module")
def request_data():
    api.reload_data(api.app)
    return Request({"type": "http", "app": api.app, "query_string": b""})


def test_dashboard_is_bounded_and_cache_is_replaced(request_data):
    r = request_data
    raw = api.dashboard(request=r, days=365, use_filled=False)
    summary = json.loads(raw.body)
    assert len(summary["history"]) <= 365
    assert len(raw.body) < 100_000
    assert all(q["status"] == "Current" for q in summary["quality"]
               if q["category"] == "NECC" and q["market"] in {s["market"] for s in summary["snapshot"]})
    assert len(summary["snapshot"]) == summary["latest"]["coverage"]
    assert api.dashboard(request=r, days=365, use_filled=False).body is raw.body
    api.reload_data(api.app)
    assert not api.app.state.data.cache


def test_filter_keeps_index_base_and_serializes_missing_values(request_data):
    r = request_data
    data = api.app.state.data
    for filled in (True, False):
        result = json.loads(api.analytics_index(request=r, start_date=date(2025, 1, 1), use_filled=filled).body)
        assert result["latest"]["index"] == data.indexes[filled, False].iloc[-1]["index"]
    recent = json.loads(api.analytics_correlation(request=r, start_date=data.end.date()).body)
    assert all(x is None for row in recent["matrix"] for x in row)


def test_active_markets_match_published_necc_quotes(request_data):
    df = request_data.app.state.data.df
    current = df[(df.date == df.date.max()) & (df.category == "NECC") & df.price.notna()]
    markets = api.get_markets(request_data, category="NECC", active_only=True)["markets"]
    assert markets == sorted(current.market.unique())
    assert markets


def test_forecasts_require_a_current_necc_quote():
    # Publication must work even when a normally active market misses a day.
    dates = pd.date_range("2026-01-01", periods=42)
    quotes = pd.DataFrame({"date": dates, "price": range(600, 642)})
    df = pd.concat([
        quotes.assign(market="Ajmer", category="NECC"),
        quotes.assign(market="Namakkal", category="NECC", price=quotes.price.where(dates != dates[-1])),
        quotes.assign(market="Bhopal", category="PREVAILING"),
    ], ignore_index=True)
    data = api.Dataset(df.assign(price_filled=df.price))
    r = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(data=data))})
    assert api.get_markets(r, category="NECC", active_only=True)["markets"] == ["Ajmer"]
    forecast = json.loads(api.analytics_forecast(request=r, market="Ajmer", horizon=7).body)
    assert len(forecast["forecast"]) == 7
    assert forecast["forecast"][0]["date"] == "2026-02-12"
    for market in ("Namakkal", "Bhopal"):
        with pytest.raises(HTTPException) as error:
            api.analytics_forecast(request=r, market=market)
        assert error.value.status_code == 404


def test_refresh_errors_do_not_report_success(monkeypatch, request_data):
    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="failed"))
    previous = api.app.state.data
    with pytest.raises(RuntimeError):
        api.refresh(api.app)
    assert api.app.state.data is previous


def test_price_series_labels_and_exact_category(request_data):
    df = api.app.state.data.df
    sample = df[(df.category == "NECC") & (df.fill_method == "linear_interpolation")].iloc[-1]
    for fill in (True, False):
        data = api.filter_prices(df, sample.date, sample.date, sample.market, "NECC", fill, True)
        assert len(data) == 1
        record = api.to_json_records(data)[0]
        assert record["price_raw"] is None
        assert record["is_imputed"] is fill
        assert (record["price"] is not None) is fill


def test_legacy_snapshot_always_has_numeric_changes(request_data):
    r = request_data
    legacy = json.loads(api.analytics_snapshot(request=r).body)["snapshot"]
    full = json.loads(api.analytics_snapshot(request=r, include_incomplete=True).body)["snapshot"]
    assert full == [{k: v for k, v in m.items() if k != "trend"} for m in r.app.state.data.snapshots[False]]
    assert legacy == [m for m in full if all(m[days] is not None for days in ("1D", "7D", "30D"))]
