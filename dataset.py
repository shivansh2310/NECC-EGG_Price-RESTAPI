"""Immutable price snapshot with a bounded, generation-local response cache."""
from collections import OrderedDict
from functools import wraps
from concurrent.futures import Future
from threading import BoundedSemaphore, Lock

import numpy as np
import pandas as pd
from fastapi import HTTPException, Response
from fastapi.responses import JSONResponse

from analytics.index_engine import latest_market_snapshot, national_index
from analytics.market_metadata import MARKETS


def records(frame):
    values = frame.replace([np.inf, -np.inf], np.nan)
    return values.astype(object).where(values.notna(), None).to_dict(orient="records")


def dated(frame):
    return records(frame.assign(date=frame.date.dt.strftime("%Y-%m-%d")))


class Dataset:
    def __init__(self, frame):
        self.df = frame
        self.cache = OrderedDict()
        self.size = 0
        self.lock = Lock()
        self.pending = {}
        self.slots = BoundedSemaphore(4)
        self.end = frame.loc[frame.price.notna(), "date"].max()
        self.quality = self._quality()
        self.prices = {}
        self.indexes = {}
        self.snapshots = {}
        necc = frame[frame.category == "NECC"]
        weights = {name: data[2] for name, data in MARKETS.items()}
        for filled in (False, True):
            prices = necc[["date", "market", "price_filled" if filled else "price"]].copy()
            prices.columns = ["date", "market", "price"]
            self.prices[filled] = prices
            for weighted in (False, True):
                self.indexes[filled, weighted] = national_index(prices, weights if weighted else None)
            month = prices[prices.date >= self.end - pd.Timedelta(days=30)]
            snap = latest_market_snapshot(month)
            trends = month.pivot(index="date", columns="market", values="price")
            self.snapshots[filled] = [
                dict(row, trend=[None if pd.isna(v) else v for v in trends[row["market"]].tolist()])
                for row in records(snap)
            ]

    def _quality(self):
        result = []
        for (category, market), group in self.df.groupby(["category", "market"]):
            obs = group[group.price.notna()]
            if obs.empty:
                continue
            last = obs.iloc[-1]
            days = (self.end - last.date).days
            active = group[group.date.between(obs.date.iloc[0], last.date)]
            result.append(dict(
                category=category, market=market, first_date=str(obs.date.iloc[0].date()),
                last_date=str(last.date.date()), last_price=float(last.price),
                days_since_observation=int(days), observed=len(obs),
                estimated=int(active.price_filled.count() - len(obs)),
                missing=int(active.price_filled.isna().sum()),
                status="Current" if days == 0 else "Stale" if days <= 30 else "Inactive",
            ))
        return result

    def serialize(self, key, compute):
        """Requests for the same calculation share one in-progress computation."""
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            owner = key not in self.pending
            if owner:
                self.pending[key] = Future()
            pending = self.pending[key]
        if not owner:
            return pending.result()
        try:
            if not self.slots.acquire(timeout=5):
                raise HTTPException(503, "Analytics busy. Try again shortly.", headers={"Retry-After": "5"})
            try:
                body = JSONResponse(compute()).body
                self.remember(key, body)
                pending.set_result(body)
                return body
            finally:
                self.slots.release()
        except Exception as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[key]

    def remember(self, key, body):
        with self.lock:
            if key in self.cache or len(body) > 4_000_000:
                return
            self.cache[key] = body
            self.size += len(body)
            while self.size > 24_000_000 or len(self.cache) > 128:
                self.size -= len(self.cache.popitem(last=False)[1])


def cached(func):
    """Store serialized success responses. Reload swaps the entire Dataset."""
    @wraps(func)
    def wrapper(request, **kwargs):
        data = request.app.state.data
        request.state.data = data
        key = (func.__name__, tuple(sorted(kwargs.items())))
        try:
            body = data.serialize(key, lambda: func(request=request, **kwargs))
        except (KeyError, ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(body, media_type="application/json", headers={"Cache-Control": "private, max-age=60"})
    return wrapper
