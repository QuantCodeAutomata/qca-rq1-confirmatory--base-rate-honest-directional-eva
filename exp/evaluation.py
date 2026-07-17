"""Core evaluation functions shared by all five LoRA-TimesFM experiments.

All directional labels use **strict greater-than** (ties count as 0 = "not up").
The always-up baseline ``y_au`` is 1 for every window.
"""

import numpy as np
import pandas as pd

from src.metrics import (
    always_up_accuracy,
    balanced_accuracy,
    directional_accuracy,
    excess_accuracy,
    mcc,
)
from src.statistics import block_bootstrap_ci, mcnemar_test


# ---------------------------------------------------------------------------
# Endpoint extraction
# ---------------------------------------------------------------------------


def extract_endpoint_forecast(forecast_path: np.ndarray, h: int) -> float:
    """Extract the h-step endpoint from a 128-step forecast path.

    The forecast path is **zero-indexed** inside the array but the horizon ``h``
    is **one-indexed** so that horizon 1 is the next-step prediction.

    Args:
        forecast_path: 1-D numpy array of length ≥ h (z-score space).
        h: Forecast horizon in {1, …, 128}.

    Returns:
        Scalar z-score value at position h − 1.

    Raises:
        AssertionError: If ``h`` is out of range.
    """
    assert 1 <= h <= len(forecast_path), (
        f"Horizon h={h} out of range for forecast of length {len(forecast_path)}."
    )
    return float(forecast_path[h - 1])


# ---------------------------------------------------------------------------
# Window scoring
# ---------------------------------------------------------------------------


def score_windows_for_horizon(
    windows: list,
    model_forecasts: dict,
    horizon: int,
    zscore_params: dict,
) -> pd.DataFrame:
    """Score all windows for a single forecast horizon.

    Directional label definition (both realized and predicted):
        - ``z_origin = window['context'][-1]``  (z-score at end of context)
        - ``y_true_dir  = 1  if  target[h-1]   > z_origin  else  0``
        - ``y_pred_dir  = 1  if  z_hat[h-1]    > z_origin  else  0``
        - ``y_au_dir    = 1``  (always-up baseline)

    Price-space conversion for reference (not used in direction scoring):
        ``P = exp(sigma * z + mu)``

    Windows missing from ``model_forecasts`` or whose target is shorter than
    ``horizon`` are silently skipped.

    Args:
        windows: List of window dicts with keys
            ``ticker``, ``origin_date``, ``context``, ``target``,
            ``price_at_origin``.
        model_forecasts: ``{(ticker, origin_date_str): np.ndarray[128]}``
            Pre-computed model outputs in z-score space.
        horizon: Forecast horizon h ∈ {1, …, 128}.
        zscore_params: ``{ticker: {'mu': float, 'sigma': float}}``
            Used for potential price-space operations; direction scoring is
            performed in z-space (equivalent by monotonicity of exp).

    Returns:
        DataFrame with columns:
            ``ticker``, ``origin_date``, ``y_true_dir``, ``y_pred_dir``,
            ``y_au_dir``.
    """
    rows: list = []

    for w in windows:
        ticker = w["ticker"]
        origin_date = w["origin_date"]
        key = (ticker, str(origin_date))

        if key not in model_forecasts:
            continue
        if len(w["target"]) < horizon:
            continue

        z_origin = float(w["context"][-1])
        z_true_h = float(w["target"][horizon - 1])
        z_pred_h = float(model_forecasts[key][horizon - 1])

        rows.append(
            {
                "ticker": ticker,
                "origin_date": str(origin_date),
                "y_true_dir": int(z_true_h > z_origin),
                "y_pred_dir": int(z_pred_h > z_origin),
                "y_au_dir": 1,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["ticker", "origin_date", "y_true_dir", "y_pred_dir", "y_au_dir"]
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fold aggregation
# ---------------------------------------------------------------------------


def aggregate_results_over_folds(
    fold_results: list,
    split: str,
    horizons: list,
) -> dict:
    """Pool per-fold DataFrames and compute per-horizon directional metrics.

    Each DataFrame in ``fold_results`` must have columns:
    ``y_true_dir``, ``y_pred_dir``, ``y_au_dir``, ``horizon``.

    Statistical tests run on the *pooled* data across all folds:
      - McNemar test (model vs always-up)
      - Moving-block bootstrap 95 % CI for excess accuracy

    Args:
        fold_results: List of DataFrames (one per fold) each containing all
            evaluated horizons as rows distinguished by a ``'horizon'`` column.
        split: Informational label (``'holdout'`` or ``'seen'``).
        horizons: List of horizon values to aggregate.

    Returns:
        Dict keyed by horizon (int) with values:

        .. code-block:: text

            {
                'n_windows': int,
                'acc_model': float,
                'acc_au': float,
                'excess_acc': float,
                'balanced_acc': float,
                'mcc': float,
                'mcnemar': {statistic, p_value, b, c, exact},
                'bootstrap_ci': {lower, upper, point_estimate, block_size},
                'split': str,
            }
    """
    if not fold_results:
        return {}

    pooled = pd.concat(fold_results, ignore_index=True)
    results: dict = {}

    for h in horizons:
        df_h = pooled[pooled["horizon"] == h]
        if len(df_h) == 0:
            continue

        y_true = df_h["y_true_dir"].values.astype(int)
        y_pred = df_h["y_pred_dir"].values.astype(int)
        y_au = df_h["y_au_dir"].values.astype(int)

        acc_model = directional_accuracy(y_true, y_pred)
        acc_au = always_up_accuracy(y_true)
        excess = acc_model - acc_au

        mcn = mcnemar_test(y_true, y_pred, y_au)

        diff = (y_pred == y_true).astype(float) - (y_au == y_true).astype(float)
        ci = block_bootstrap_ci(diff, np.mean, n_boot=1000, seed=42)

        results[h] = {
            "n_windows": int(len(df_h)),
            "acc_model": float(acc_model),
            "acc_au": float(acc_au),
            "excess_acc": float(excess),
            "balanced_acc": float(balanced_accuracy(y_true, y_pred)),
            "mcc": float(mcc(y_true, y_pred)),
            "mcnemar": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in mcn.items()},
            "bootstrap_ci": {k: float(v) if not isinstance(v, bool) else v
                             for k, v in ci.items()},
            "split": split,
        }

    return results


# ---------------------------------------------------------------------------
# Point-forecast errors
# ---------------------------------------------------------------------------


def compute_point_errors(
    windows: list,
    model_forecasts: dict,
    horizon: int,
    zscore_params: dict,
    naive_mae_per_ticker: dict,
) -> pd.DataFrame:
    """Compute per-window point forecast errors in price space.

    Converts model z-score forecasts to price space via
    ``P = exp(sigma * z + mu)``, then computes absolute error, squared
    error, absolute percentage error, and absolute scaled error.

    Args:
        windows: Evaluation window dicts (keys: ``ticker``, ``origin_date``,
            ``context``, ``target``, ``price_at_origin``).
        model_forecasts: ``{(ticker, origin_date_str): np.ndarray[128]}``
        horizon: Horizon h ∈ {1, …, 128}.
        zscore_params: ``{ticker: {'mu': float, 'sigma': float}}``
        naive_mae_per_ticker: ``{ticker: float}`` in-sample naive MAE
            (denominator for MASE).

    Returns:
        DataFrame with columns:
            ``ticker``, ``origin_date``, ``y_true``, ``y_pred``,
            ``ae``, ``se``, ``ape``, ``ase``.
    """
    rows: list = []

    for w in windows:
        ticker = w["ticker"]
        origin_date = w["origin_date"]
        key = (ticker, str(origin_date))

        if key not in model_forecasts:
            continue
        if len(w["target"]) < horizon:
            continue
        if ticker not in zscore_params:
            continue

        mu = zscore_params[ticker]["mu"]
        sigma = zscore_params[ticker]["sigma"]

        z_true_h = float(w["target"][horizon - 1])
        z_pred_h = float(model_forecasts[key][horizon - 1])

        y_true = float(np.exp(sigma * z_true_h + mu))
        y_pred = float(np.exp(sigma * z_pred_h + mu))

        ae = abs(y_true - y_pred)
        se = (y_true - y_pred) ** 2
        denom = abs(y_true) + 1e-8
        ape = ae / denom * 100.0
        naive_mae = naive_mae_per_ticker.get(ticker, 1e-8)
        # naive_mae is in z-score space; scale to price space approx via sigma
        naive_mae_price = max(naive_mae * sigma * y_true, 1e-8)
        ase = ae / naive_mae_price

        rows.append(
            {
                "ticker": ticker,
                "origin_date": str(origin_date),
                "y_true": y_true,
                "y_pred": y_pred,
                "ae": ae,
                "se": se,
                "ape": ape,
                "ase": ase,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["ticker", "origin_date", "y_true", "y_pred",
                     "ae", "se", "ape", "ase"]
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Forecast generation helper
# ---------------------------------------------------------------------------


def generate_forecasts(
    model,
    windows: list,
) -> dict:
    """Generate model forecasts for all windows.

    Args:
        model: An object with a ``forecast(context, horizon=128)`` method
            (e.g. :class:`~src.model.SurrogateTimesFM`).
        windows: List of window dicts containing ``'context'`` arrays.

    Returns:
        ``{(ticker, origin_date_str): np.ndarray[128]}``
    """
    forecasts: dict = {}
    model.eval_mode()
    for w in windows:
        key = (w["ticker"], str(w["origin_date"]))
        if key not in forecasts:
            forecasts[key] = model.forecast(w["context"], horizon=128)
    return forecasts
