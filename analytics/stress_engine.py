from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.correlation_engine import price_matrix


def _rolling_z_score(series: pd.Series, window: int = 365) -> pd.Series:
    minimum = min(60, max(10, window // 4))
    mean = series.rolling(window, min_periods=minimum).mean()
    std = series.rolling(window, min_periods=minimum).std()
    return (series - mean) / std.replace(0, np.nan)


def market_stress_index(prices: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Composite stress score from volatility, dispersion, decoupling and divergence."""
    matrix = price_matrix(prices)
    if matrix.empty:
        return pd.DataFrame()
    returns = matrix.pct_change(fill_method=None)
    national_return = returns.mean(axis=1)

    volatility = national_return.rolling(window, min_periods=7).std()
    dispersion = matrix.std(axis=1) / matrix.mean(axis=1).replace(0, np.nan)
    divergence = returns.sub(national_return, axis=0).abs().mean(axis=1).rolling(window, min_periods=7).mean()

    decoupling = 1 - _mean_correlation(returns, window)

    components = pd.DataFrame(
        {
            "volatility": volatility,
            "dispersion": dispersion,
            "decoupling": decoupling,
            "divergence": divergence,
        }
    )
    standardized = components.apply(_rolling_z_score).clip(-3, 3)
    composite = standardized.mean(axis=1, skipna=False)
    score = composite.rolling(365, min_periods=60).rank(pct=True) * 100
    result = components.assign(score=score)
    result["regime"] = pd.cut(
        result["score"], bins=[-np.inf, 60, 80, np.inf], labels=["Normal", "Watch", "Stress"]
    ).astype(object)
    return result.reset_index(names="date")



def _mean_correlation(returns: pd.DataFrame, window: int) -> pd.Series:
    """Pairwise-complete rolling Pearson correlations with bounded working memory."""
    data = returns.to_numpy(dtype=float)
    total = np.zeros(len(data))
    count = np.zeros(len(data))

    def moving(values):
        sums = np.cumsum(values, axis=0, dtype=float)
        sums[window:] -= sums[:-window].copy()
        return sums

    # Process one market against the remaining columns at a time.
    for i in range(data.shape[1] - 1):
        left, right = data[:, i:i+1], data[:, i+1:]
        valid = np.isfinite(left) & np.isfinite(right)
        x, y = np.where(valid, left, 0), np.where(valid, right, 0)
        n, sx, sy = moving(valid), moving(x), moving(y)
        vx, vy = n * moving(x*x) - sx*sx, n * moving(y*y) - sy*sy
        good = (n >= 7) & (vx > 1e-12) & (vy > 1e-12)
        corr = np.divide(n * moving(x*y) - sx*sy, np.sqrt(np.maximum(vx*vy, 0)),
                         out=np.zeros_like(n), where=good)
        total += corr.clip(-1, 1).sum(axis=1)
        count += good.sum(axis=1)
    return pd.Series(np.divide(total, count, out=np.full(len(data), np.nan), where=count > 0),
                     index=returns.index)
