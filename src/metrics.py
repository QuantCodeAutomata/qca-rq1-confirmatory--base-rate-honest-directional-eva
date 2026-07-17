"""Evaluation metrics for directional and point-forecast assessment.

Covers binary directional accuracy (including always-up baselines), balanced
accuracy, MCC, classical regression metrics (MAE, RMSE, sMAPE, MASE), and
probabilistic metrics (pinball loss, empirical coverage).
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

_EPSILON = 1e-8


# ---------------------------------------------------------------------------
# Directional metrics
# ---------------------------------------------------------------------------


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correct directional calls.

    Args:
        y_true: Binary ground-truth labels (1=up, 0=down/flat).
        y_pred: Binary predicted labels (1=up, 0=down/flat).

    Returns:
        Fraction of matches in [0, 1].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def always_up_accuracy(y_true: np.ndarray) -> float:
    """Empirical fraction of up-moves — accuracy of the always-up baseline.

    Args:
        y_true: Binary ground-truth labels (1=up, 0=down/flat).

    Returns:
        Fraction of 1s in y_true.
    """
    y_true = np.asarray(y_true)
    return float(np.mean(y_true == 1))


def excess_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Model directional accuracy minus the always-up baseline accuracy.

    Args:
        y_true: Binary ground-truth labels.
        y_pred: Binary predicted labels.

    Returns:
        Signed excess accuracy; positive means model beats always-up.
    """
    return directional_accuracy(y_true, y_pred) - always_up_accuracy(y_true)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy — average recall across classes.

    Uses :func:`sklearn.metrics.balanced_accuracy_score`.

    Args:
        y_true: Binary ground-truth labels.
        y_pred: Binary predicted labels.

    Returns:
        Balanced accuracy in [0, 1].
    """
    return float(balanced_accuracy_score(np.asarray(y_true), np.asarray(y_pred)))


def mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews correlation coefficient.

    Uses :func:`sklearn.metrics.matthews_corrcoef`.

    Args:
        y_true: Binary ground-truth labels.
        y_pred: Binary predicted labels.

    Returns:
        MCC in [-1, 1].
    """
    return float(matthews_corrcoef(np.asarray(y_true), np.asarray(y_pred)))


def compute_directional_labels(
    prices_current: np.ndarray,
    prices_future: np.ndarray,
) -> np.ndarray:
    """Convert price levels to binary up/down labels.

    Args:
        prices_current: Array of current (or entry) price levels, shape (N,).
        prices_future: Array of future (or exit) price levels, shape (N,).

    Returns:
        Integer array of shape (N,): 1 where prices_future > prices_current,
        else 0 (strict greater-than).
    """
    prices_current = np.asarray(prices_current, dtype=float)
    prices_future = np.asarray(prices_future, dtype=float)
    return (prices_future > prices_current).astype(int)


# ---------------------------------------------------------------------------
# Regression / point-forecast metrics
# ---------------------------------------------------------------------------


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        MAE as a non-negative float.
    """
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        RMSE as a non-negative float.
    """
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(err ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric mean absolute percentage error (in percent).

    ``sMAPE = mean(2 * |y_t - yhat_t| / (|y_t| + |yhat_t| + ε)) * 100``

    The ``1e-8`` denominator guard prevents division by zero when both
    the actual and predicted values are zero.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        sMAPE in [0, 200].
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred) + _EPSILON
    return float(np.mean(numerator / denominator) * 100.0)


def mase(y_true: np.ndarray, y_pred: np.ndarray, naive_mae: float) -> float:
    """Mean absolute scaled error.

    ``MASE = MAE(y_true, y_pred) / naive_mae``

    The naive MAE (mean absolute one-step difference on the training period)
    is supplied externally to avoid data leakage at evaluation time.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.
        naive_mae: Mean absolute one-step difference computed on the
            in-sample training series; see :func:`compute_naive_mae`.

    Returns:
        MASE; values < 1 indicate the model beats the naïve baseline.
    """
    return mae(y_true, y_pred) / naive_mae


def compute_naive_mae(train_series: np.ndarray) -> float:
    """Mean absolute one-step difference of the training series.

    This is the denominator used in :func:`mase`.

    Args:
        train_series: In-sample price (or z-score) series, shape (T,).

    Returns:
        Non-negative float.
    """
    train_series = np.asarray(train_series, dtype=float)
    return float(np.mean(np.abs(np.diff(train_series))))


# ---------------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------------


def pinball_loss(
    y_true: np.ndarray,
    y_quantile: np.ndarray,
    tau: float,
) -> float:
    """Pinball (quantile) loss for a given coverage level τ.

    ``L_τ(y, q) = mean(τ·max(y-q, 0) + (1-τ)·max(q-y, 0))``

    Args:
        y_true: Ground-truth values, shape (N,).
        y_quantile: Predicted quantile values at level τ, shape (N,).
        tau: Quantile level in (0, 1).

    Returns:
        Mean pinball loss (non-negative float).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_quantile = np.asarray(y_quantile, dtype=float)
    err = y_true - y_quantile
    return float(np.mean(np.where(err >= 0.0, tau * err, (tau - 1.0) * err)))


def empirical_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of observations falling within a prediction interval.

    Args:
        y_true: Ground-truth values, shape (N,).
        lower: Lower bound of the prediction interval, shape (N,).
        upper: Upper bound of the prediction interval, shape (N,).

    Returns:
        Empirical coverage in [0, 1].
    """
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------


def aggregate_directional_metrics(results: list[dict]) -> dict:
    """Pool per-window directional predictions and compute aggregate metrics.

    Args:
        results: List of per-window dicts, each containing:
            - ``'y_true'``: np.ndarray of binary ground-truth labels
            - ``'y_pred_dir'``: np.ndarray of binary model predictions
            - ``'y_au_dir'``: np.ndarray of always-up predictions (all ones)

    Returns:
        Dict with keys:
            - ``'acc_model'``: pooled model directional accuracy
            - ``'acc_au'``: pooled always-up accuracy (empirical up rate)
            - ``'excess_acc'``: acc_model − acc_au
            - ``'balanced_acc'``: pooled balanced accuracy
            - ``'mcc'``: pooled Matthews correlation coefficient
    """
    all_y_true = np.concatenate([np.asarray(r["y_true"]) for r in results])
    all_y_pred = np.concatenate([np.asarray(r["y_pred_dir"]) for r in results])
    all_y_au = np.concatenate([np.asarray(r["y_au_dir"]) for r in results])

    return {
        "acc_model": directional_accuracy(all_y_true, all_y_pred),
        "acc_au": directional_accuracy(all_y_true, all_y_au),
        "excess_acc": excess_accuracy(all_y_true, all_y_pred),
        "balanced_acc": balanced_accuracy(all_y_true, all_y_pred),
        "mcc": mcc(all_y_true, all_y_pred),
    }
