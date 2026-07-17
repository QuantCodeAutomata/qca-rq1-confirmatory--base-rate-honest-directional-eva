"""Tests for src/metrics.py — directional, point-forecast, and probabilistic metrics."""

import numpy as np
import pytest

from src.metrics import (
    aggregate_directional_metrics,
    always_up_accuracy,
    balanced_accuracy,
    compute_directional_labels,
    compute_naive_mae,
    directional_accuracy,
    empirical_coverage,
    excess_accuracy,
    mae,
    mase,
    mcc,
    pinball_loss,
    rmse,
    smape,
)


# ---------------------------------------------------------------------------
# Directional accuracy
# ---------------------------------------------------------------------------


def test_directional_accuracy_perfect():
    y = np.array([1, 0, 1, 0])
    assert directional_accuracy(y, y) == 1.0


def test_directional_accuracy_zero():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1])
    assert directional_accuracy(y_true, y_pred) == 0.0


def test_directional_accuracy_half():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    assert directional_accuracy(y_true, y_pred) == pytest.approx(0.5)


def test_directional_accuracy_range():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_pred = rng.integers(0, 2, 200)
    acc = directional_accuracy(y_true, y_pred)
    assert 0.0 <= acc <= 1.0


def test_directional_accuracy_single_element():
    assert directional_accuracy(np.array([1]), np.array([1])) == 1.0
    assert directional_accuracy(np.array([1]), np.array([0])) == 0.0


# ---------------------------------------------------------------------------
# Always-up accuracy
# ---------------------------------------------------------------------------


def test_always_up_all_up():
    y_true = np.array([1, 1, 1])
    assert always_up_accuracy(y_true) == 1.0


def test_always_up_all_down():
    y_true = np.array([0, 0, 0])
    assert always_up_accuracy(y_true) == 0.0


def test_always_up_mixed():
    y_true = np.array([1, 0, 1, 0])
    assert always_up_accuracy(y_true) == pytest.approx(0.5)


def test_always_up_empirical_fraction():
    y_true = np.array([1, 1, 1, 0])  # 75% up
    assert always_up_accuracy(y_true) == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Excess accuracy
# ---------------------------------------------------------------------------


def test_excess_accuracy_all_correct_all_up():
    # model perfect, all labels are 1 → excess = 1 - 1 = 0
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([1, 1, 1, 1])
    assert excess_accuracy(y_true, y_pred) == pytest.approx(0.0)


def test_excess_accuracy_positive():
    # model correct on both up and down, always-up correct on only up
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])  # acc=1.0, au=0.5 → excess=+0.5
    assert excess_accuracy(y_true, y_pred) == pytest.approx(0.5)


def test_excess_accuracy_negative():
    # model always wrong → acc=0, always-up acc=0.5 → excess=-0.5
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1])
    assert excess_accuracy(y_true, y_pred) == pytest.approx(-0.5)


def test_excess_accuracy_symmetric_definition():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    result = excess_accuracy(y_true, y_pred)
    expected = directional_accuracy(y_true, y_pred) - always_up_accuracy(y_true)
    assert result == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Balanced accuracy and MCC
# ---------------------------------------------------------------------------


def test_balanced_accuracy_perfect():
    y = np.array([1, 0, 1, 0])
    assert balanced_accuracy(y, y) == pytest.approx(1.0)


def test_balanced_accuracy_range():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 100)
    y_pred = rng.integers(0, 2, 100)
    ba = balanced_accuracy(y_true, y_pred)
    assert 0.0 <= ba <= 1.0


def test_mcc_perfect():
    y = np.array([1, 0, 1, 0, 1])
    assert mcc(y, y) == pytest.approx(1.0)


def test_mcc_worst():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1])
    assert mcc(y_true, y_pred) == pytest.approx(-1.0)


def test_mcc_range():
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 200)
    y_pred = rng.integers(0, 2, 200)
    m = mcc(y_true, y_pred)
    assert -1.0 <= m <= 1.0


# ---------------------------------------------------------------------------
# Directional label computation
# ---------------------------------------------------------------------------


def test_compute_directional_labels_basic():
    p_cur = np.array([100.0, 100.0, 100.0])
    p_fut = np.array([101.0, 99.0, 100.0])
    labels = compute_directional_labels(p_cur, p_fut)
    assert list(labels) == [1, 0, 0]  # strict gt; tie → 0


def test_compute_directional_labels_dtype():
    p_cur = np.array([50.0, 60.0])
    p_fut = np.array([55.0, 55.0])
    labels = compute_directional_labels(p_cur, p_fut)
    assert labels.dtype == int


def test_compute_directional_labels_all_up():
    p_cur = np.array([10.0, 20.0, 30.0])
    p_fut = p_cur + 1.0
    assert list(compute_directional_labels(p_cur, p_fut)) == [1, 1, 1]


def test_compute_directional_labels_all_down():
    p_cur = np.array([10.0, 20.0, 30.0])
    p_fut = p_cur - 1.0
    assert list(compute_directional_labels(p_cur, p_fut)) == [0, 0, 0]


# ---------------------------------------------------------------------------
# MAE and RMSE
# ---------------------------------------------------------------------------


def test_mae_perfect():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == pytest.approx(0.0)


def test_mae_known_value():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 3.0, 4.0])  # errors all 1
    assert mae(y_true, y_pred) == pytest.approx(1.0)


def test_mae_nonneg():
    rng = np.random.default_rng(3)
    y_true = rng.normal(0, 1, 100)
    y_pred = rng.normal(0, 1, 100)
    assert mae(y_true, y_pred) >= 0.0


def test_rmse_perfect():
    y = np.array([4.0, 5.0, 6.0])
    assert rmse(y, y) == pytest.approx(0.0)


def test_rmse_known_value():
    y_true = np.array([0.0, 0.0])
    y_pred = np.array([3.0, 4.0])  # errors 3 and 4 → rmse = sqrt((9+16)/2) = 3.535
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(12.5))


def test_rmse_ge_mae():
    rng = np.random.default_rng(4)
    y_true = rng.normal(0, 1, 100)
    y_pred = rng.normal(0, 1, 100)
    assert rmse(y_true, y_pred) >= mae(y_true, y_pred) - 1e-12


# ---------------------------------------------------------------------------
# sMAPE
# ---------------------------------------------------------------------------


def test_smape_perfect():
    y = np.array([1.0, 2.0, 3.0])
    assert smape(y, y) == pytest.approx(0.0, abs=1e-6)


def test_smape_bounded():
    rng = np.random.default_rng(5)
    y_true = np.abs(rng.normal(10, 2, 50)) + 0.1
    y_pred = np.abs(rng.normal(10, 2, 50)) + 0.1
    s = smape(y_true, y_pred)
    assert 0.0 <= s <= 200.0


def test_smape_symmetric():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    # swapping should give same result
    assert smape(y_true, y_pred) == pytest.approx(smape(y_pred, y_true))


# ---------------------------------------------------------------------------
# MASE
# ---------------------------------------------------------------------------


def test_mase_perfect_forecast():
    # If model error = 0, MASE = 0
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = y_true.copy()
    assert mase(y_true, y_pred, naive_mae=1.0) == pytest.approx(0.0)


def test_mase_beats_naive():
    y_true = np.array([10.0, 12.0, 11.0])
    y_pred = np.array([10.5, 11.5, 11.2])
    naive = 1.5  # naive MAE in price space
    m = mase(y_true, y_pred, naive_mae=naive)
    assert m < 1.0  # model beats naive


def test_compute_naive_mae_basic():
    series = np.array([1.0, 2.0, 3.0, 4.0])  # diff=[1,1,1] → mae=1
    assert compute_naive_mae(series) == pytest.approx(1.0)


def test_compute_naive_mae_nonneg():
    rng = np.random.default_rng(6)
    series = rng.normal(0, 1, 100)
    assert compute_naive_mae(series) >= 0.0


def test_compute_naive_mae_constant():
    series = np.array([5.0, 5.0, 5.0, 5.0])
    assert compute_naive_mae(series) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------------


def test_pinball_loss_at_median():
    # τ=0.5 → pinball is half MAE
    y_true = np.array([1.0, 3.0, 5.0])
    y_q = np.array([2.0, 2.0, 4.0])  # errors: -1, +1, +1
    pl = pinball_loss(y_true, y_q, tau=0.5)
    expected = 0.5 * mae(y_true, y_q)
    assert pl == pytest.approx(expected)


def test_pinball_loss_nonneg():
    rng = np.random.default_rng(7)
    y_true = rng.normal(0, 1, 100)
    y_q = rng.normal(0, 1, 100)
    assert pinball_loss(y_true, y_q, tau=0.1) >= 0.0


def test_empirical_coverage_full():
    y_true = np.array([1.0, 2.0, 3.0])
    lower = np.array([0.5, 1.5, 2.5])
    upper = np.array([1.5, 2.5, 3.5])
    assert empirical_coverage(y_true, lower, upper) == pytest.approx(1.0)


def test_empirical_coverage_none():
    y_true = np.array([1.0, 2.0, 3.0])
    lower = np.array([5.0, 6.0, 7.0])
    upper = np.array([6.0, 7.0, 8.0])
    assert empirical_coverage(y_true, lower, upper) == pytest.approx(0.0)


def test_empirical_coverage_range():
    rng = np.random.default_rng(8)
    y_true = rng.normal(0, 1, 100)
    lower = y_true - 0.5
    upper = y_true + 0.5
    cov = empirical_coverage(y_true, lower, upper)
    assert 0.0 <= cov <= 1.0


# ---------------------------------------------------------------------------
# Aggregate helper
# ---------------------------------------------------------------------------


def test_aggregate_directional_metrics_correctness():
    y_true = np.array([1, 0, 1, 0, 1])
    y_pred = np.array([1, 0, 1, 0, 1])
    y_au = np.ones(5, dtype=int)
    results = [{"y_true": y_true, "y_pred_dir": y_pred, "y_au_dir": y_au}]
    out = aggregate_directional_metrics(results)
    assert out["acc_model"] == pytest.approx(1.0)
    assert out["acc_au"] == pytest.approx(0.6)  # 3/5 ups
    assert "excess_acc" in out
    assert "balanced_acc" in out
    assert "mcc" in out


def test_aggregate_directional_metrics_multiple_results():
    y_true1 = np.array([1, 0])
    y_pred1 = np.array([1, 1])
    y_au1 = np.array([1, 1])

    y_true2 = np.array([0, 1])
    y_pred2 = np.array([0, 0])
    y_au2 = np.array([1, 1])

    results = [
        {"y_true": y_true1, "y_pred_dir": y_pred1, "y_au_dir": y_au1},
        {"y_true": y_true2, "y_pred_dir": y_pred2, "y_au_dir": y_au2},
    ]
    out = aggregate_directional_metrics(results)
    # Pooled: y_true=[1,0,0,1], y_pred=[1,1,0,0] → 2/4 correct
    assert out["acc_model"] == pytest.approx(0.5)
