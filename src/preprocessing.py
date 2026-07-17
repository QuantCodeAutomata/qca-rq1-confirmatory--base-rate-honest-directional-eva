"""Preprocessing utilities for LoRA fine-tuned TimesFM directional forecast experiments.

Covers log-price computation, z-score normalization, and sliding-window construction
used throughout training and evaluation pipelines.
"""

import warnings

import numpy as np
import pandas as pd

_EPSILON = 1e-8


def compute_log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute natural log of prices for each column.

    Args:
        prices: DataFrame of raw price levels, shape (T, n_tickers).

    Returns:
        DataFrame of log prices with the same index and columns.
    """
    return np.log(prices)


def fit_zscore_params(
    log_prices: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> dict:
    """Fit per-ticker z-score parameters on a training period.

    The fitting window is the half-open interval [start_date, end_date).

    Args:
        log_prices: DataFrame of log prices, shape (T, n_tickers).
        start_date: Inclusive start of the fitting window (ISO string).
        end_date: Exclusive end of the fitting window (ISO string).

    Returns:
        Nested dict ``{ticker: {'mu': float, 'sigma': float}}``.
        If a ticker's in-sample std is zero, sigma is set to ``1e-8``
        and a warning is emitted.
    """
    mask = (log_prices.index >= pd.Timestamp(start_date)) & (
        log_prices.index < pd.Timestamp(end_date)
    )
    subset = log_prices.loc[mask]

    params: dict = {}
    for ticker in log_prices.columns:
        mu = float(subset[ticker].mean())
        sigma = float(subset[ticker].std(ddof=1))

        if not np.isfinite(sigma) or sigma == 0.0:
            warnings.warn(
                f"sigma=0 (or NaN) for ticker '{ticker}' in [{start_date}, {end_date}); "
                f"setting sigma={_EPSILON}.",
                RuntimeWarning,
                stacklevel=2,
            )
            sigma = _EPSILON

        params[ticker] = {"mu": mu, "sigma": sigma}

    return params


def transform_zscore(log_prices: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Apply per-ticker z-score normalization using pre-fitted parameters.

    Args:
        log_prices: DataFrame of log prices, shape (T, n_tickers).
        params: Output of :func:`fit_zscore_params`.

    Returns:
        DataFrame of z-scored values with the same index and columns.
    """
    result = pd.DataFrame(index=log_prices.index, columns=log_prices.columns, dtype=float)
    for ticker in log_prices.columns:
        mu = params[ticker]["mu"]
        sigma = params[ticker]["sigma"]
        result[ticker] = (log_prices[ticker] - mu) / sigma
    return result


def inverse_transform_zscore(z_scores: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Invert z-score normalization to recover log prices.

    Args:
        z_scores: DataFrame of z-scored values, shape (T, n_tickers).
        params: Output of :func:`fit_zscore_params`.

    Returns:
        DataFrame of log prices with the same index and columns.
    """
    result = pd.DataFrame(index=z_scores.index, columns=z_scores.columns, dtype=float)
    for ticker in z_scores.columns:
        mu = params[ticker]["mu"]
        sigma = params[ticker]["sigma"]
        result[ticker] = z_scores[ticker] * sigma + mu
    return result


def build_forecast_windows(
    z_series: pd.Series,
    context_len: int = 512,
    horizon: int = 128,
    stride: int = 1,
) -> list[dict]:
    """Build sliding context/target windows from a z-scored price series.

    Windows where the full context or full target is unavailable are discarded.

    Args:
        z_series: Z-scored price series with a DatetimeIndex.
        context_len: Number of time steps in each context window (default 512).
        horizon: Number of time steps in each target window (default 128).
        stride: Step size between successive window origins (default 1).

    Returns:
        List of window dicts, each containing:
            - ``'context'``: np.ndarray of shape ``(context_len,)``
            - ``'target'``: np.ndarray of shape ``(horizon,)``
            - ``'origin_idx'``: int — index of the first target observation
            - ``'origin_date'``: pd.Timestamp of the first target observation
    """
    values = z_series.to_numpy(dtype=float)
    dates = z_series.index
    n = len(values)
    min_length = context_len + horizon
    windows: list[dict] = []

    for start in range(0, n - min_length + 1, stride):
        ctx_end = start + context_len
        tgt_end = ctx_end + horizon
        context = values[start:ctx_end]
        target = values[ctx_end:tgt_end]

        if len(context) < context_len or len(target) < horizon:
            continue

        windows.append(
            {
                "context": context.copy(),
                "target": target.copy(),
                "origin_idx": ctx_end,
                "origin_date": dates[ctx_end],
            }
        )

    return windows


def build_eval_windows(
    z_series: pd.Series,
    context_len: int = 512,
    horizon_max: int = 128,
    eval_stride: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:
    """Build evaluation windows with configurable stride and optional date filtering.

    Like :func:`build_forecast_windows` but designed for non-overlapping
    evaluation periods (``eval_stride`` typically set to ``horizon_max``).

    Windows with incomplete context or target are discarded. Date filters
    apply to the window's ``origin_date`` (the first target observation).

    Args:
        z_series: Z-scored price series with a DatetimeIndex.
        context_len: Number of context time steps (default 512).
        horizon_max: Maximum forecast horizon — also the target length (default 128).
        eval_stride: Step size between successive window origins.
        start_date: Inclusive lower bound on origin_date (ISO string, optional).
        end_date: Exclusive upper bound on origin_date (ISO string, optional).

    Returns:
        List of window dicts with the same keys as :func:`build_forecast_windows`.
    """
    values = z_series.to_numpy(dtype=float)
    dates = z_series.index
    n = len(values)
    min_length = context_len + horizon_max

    ts_start = pd.Timestamp(start_date) if start_date is not None else None
    ts_end = pd.Timestamp(end_date) if end_date is not None else None

    windows: list[dict] = []

    for start in range(0, n - min_length + 1, eval_stride):
        ctx_end = start + context_len
        tgt_end = ctx_end + horizon_max
        origin_date = dates[ctx_end]

        if ts_start is not None and origin_date < ts_start:
            continue
        if ts_end is not None and origin_date >= ts_end:
            continue

        context = values[start:ctx_end]
        target = values[ctx_end:tgt_end]

        if len(context) < context_len or len(target) < horizon_max:
            continue

        windows.append(
            {
                "context": context.copy(),
                "target": target.copy(),
                "origin_idx": ctx_end,
                "origin_date": origin_date,
            }
        )

    return windows
