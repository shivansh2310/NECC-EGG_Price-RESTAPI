from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.correlation_engine import price_matrix


def national_index(prices: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Chain daily changes on common markets. Report the day's available-market mean separately."""
    matrix = price_matrix(prices)
    columns = ["date", "price", "index", "return", "volatility", "coverage"]
    if weights is not None:
        matrix = matrix.filter(items=[m for m in matrix if weights.get(m, 0) > 0])
    if matrix.empty:
        return pd.DataFrame(columns=columns)
    weight = pd.Series(1.0, index=matrix.columns) if weights is None else pd.Series(weights).reindex(matrix.columns)
    weighted = matrix.mul(weight)
    mean = weighted.sum(axis=1) / matrix.notna().mul(weight).sum(axis=1).replace(0, np.nan)
    prior = weighted.shift()
    common = weighted.notna() & prior.notna()
    change = weighted.where(common).sum(axis=1) / prior.where(common).sum(axis=1).replace(0, np.nan) - 1
    # No overlapping quotes means no measurable return for that date.
    level = (1 + change.fillna(0)).cumprod().mul(100).where(mean.notna())
    return pd.DataFrame({
        "price": mean, "index": level, "return": change,
        "volatility": change.rolling(30, min_periods=7).std() * np.sqrt(365),
        "coverage": matrix.count(axis=1),
    }).reset_index()


def latest_market_snapshot(prices: pd.DataFrame) -> pd.DataFrame:
    """Only markets quoting on the as-of day, with exact calendar comparisons."""
    pivot = price_matrix(prices)
    if pivot.empty:
        return pd.DataFrame(columns=["market", "price", "1D", "7D", "30D"])
    latest = pivot.iloc[-1].dropna()
    result = latest.to_frame("price")
    for days in (1, 7, 30):
        result[f"{days}D"] = (latest / pivot.iloc[-1-days] - 1) * 100 if len(pivot) > days else np.nan
    return result.reset_index().sort_values("1D", ascending=False, na_position="last")
