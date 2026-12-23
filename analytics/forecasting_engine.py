from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    forecast: pd.DataFrame
    metrics: dict[str, float]
    model: str


def prepare_series(prices: pd.DataFrame, market: str | None = None) -> pd.Series:
    """Create a continuous daily series from API price records."""
    frame = prices
    if market is not None:
        frame = frame[frame["market"] == market]
    if frame.empty:
        return pd.Series(dtype=float)
    series = frame.groupby("date")["price"].mean().sort_index()
    series.index = pd.DatetimeIndex(series.index)
    series = series.asfreq("D")
    # A forecast cannot silently bridge a suspension or use future observations.
    # Retain raw gaps for scoring. Fill training data only, from the past.
    if pd.isna(series.iloc[-1]):
        return pd.Series(dtype=float)
    invalid = series.ffill(limit=3).isna()
    if invalid.any():
        series = series.loc[series[invalid].index[-1]:].iloc[1:].loc[lambda s: s.notna().cummax()]
    return series.astype(float)


def _predict(train: pd.Series, horizon: int, model: str) -> np.ndarray:
    if model == "7-day seasonal naive":
        season = train.tail(min(7, len(train))).to_numpy()
        return np.resize(season, horizon)

    try:
        if model == "Exponential smoothing":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            seasonal = "add" if len(train) >= 28 else None
            period = 7 if seasonal else None
            fitted = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal=seasonal,
                seasonal_periods=period,
                initialization_method="estimated",
            ).fit(optimized=True)
            return np.asarray(fitted.forecast(horizon))
        if model == "ARIMA":
            from statsmodels.tsa.arima.model import ARIMA

            fitted = ARIMA(train, order=(2, 1, 2)).fit()
            return np.asarray(fitted.forecast(horizon))
    except (ImportError, ValueError, np.linalg.LinAlgError) as exc:
        raise RuntimeError(f"{model} could not be fitted: {exc}") from exc
    raise ValueError(f"Unknown model: {model}")


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    observed = np.isfinite(actual)
    actual, predicted = actual[observed], predicted[observed]
    error = actual - predicted
    nonzero = actual != 0
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE": float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if nonzero.any() else np.nan,
    }


def forecast_prices(
    series: pd.Series,
    horizon: int = 30,
    model: str = "Exponential smoothing",
    test_days: int = 30,
    folds: int = 1,
) -> ForecastResult:
    """Backtest a model, then refit it to produce a future forecast."""
    minimum = max(test_days * folds + 14, 35)
    if len(series) < minimum:
        raise ValueError(f"At least {minimum} daily observations are required.")

    predictions = []
    for fold in range(folds, 0, -1):
        train = series.iloc[:-test_days * fold].ffill(limit=3)
        predictions.append(_predict(train, test_days, model))
    test = series.iloc[-test_days * folds:]
    backtest = np.concatenate(predictions)
    if test.count() < 2:
        raise ValueError("Insufficient observed holdout prices.")
    metrics = error_metrics(test.to_numpy(), backtest)
    future = _predict(series.ffill(limit=3), horizon, model)

    residual_std = float(np.nanstd(test.to_numpy() - backtest, ddof=1))
    steps = np.arange(1, horizon + 1)
    uncertainty = 1.96 * residual_std * np.sqrt(steps)
    dates = pd.date_range(series.index[-1] + pd.offsets.Day(1), periods=horizon, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "forecast": future,
            "lower": np.maximum(0, future - uncertainty),
            "upper": future + uncertainty,
        }
    )
    return ForecastResult(frame, metrics, model)
