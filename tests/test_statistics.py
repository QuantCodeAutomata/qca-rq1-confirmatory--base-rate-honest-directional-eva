"""Tests for src/statistics.py — McNemar, block bootstrap, DM test, FDR."""

import numpy as np
import pytest

from src.statistics import (
    block_bootstrap_ci,
    diebold_mariano_test,
    fdr_correction,
    mcnemar_test,
    _newey_west_variance,
)


# ---------------------------------------------------------------------------
# Newey-West variance (internal helper)
# ---------------------------------------------------------------------------


def test_newey_west_variance_iid():
    """For iid draws, NW variance ≈ sample variance (zero autocorrelation)."""
    rng = np.random.default_rng(0)
    d = rng.normal(0, 1, 500)
    nw = _newey_west_variance(d, n_lags=0)
    sample_var = float(np.var(d))
    assert nw == pytest.approx(sample_var, rel=0.05)


def test_newey_west_variance_positive():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, 100)
    nw = _newey_west_variance(d, n_lags=5)
    assert nw > 0.0


def test_newey_west_variance_constant():
    """Constant series → zero variance; guard returns 1e-30."""
    d = np.ones(50)
    nw = _newey_west_variance(d, n_lags=3)
    assert nw == pytest.approx(1e-30)


# ---------------------------------------------------------------------------
# McNemar test
# ---------------------------------------------------------------------------


def test_mcnemar_same_classifier():
    """Comparing a classifier to itself → p-value = 1 (perfect agreement)."""
    y_true = np.array([1, 0, 1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1, 1, 0])
    result = mcnemar_test(y_true, y_pred, y_pred)
    # b=0, c=0 → exact: p = 1 (both wrong or both right always)
    assert result["b"] == 0
    assert result["c"] == 0
    assert result["p_value"] == pytest.approx(1.0)


def test_mcnemar_keys():
    y_true = np.array([1, 0, 1, 0])
    y_pred1 = np.array([1, 0, 1, 0])
    y_pred2 = np.ones(4, dtype=int)
    result = mcnemar_test(y_true, y_pred1, y_pred2)
    assert set(result.keys()) == {"statistic", "p_value", "b", "c", "exact"}


def test_mcnemar_exact_small_sample():
    """Exact test chosen when b+c < 25."""
    y_true = np.array([1, 0, 1, 0])
    y_pred1 = np.array([1, 0, 0, 0])
    y_pred2 = np.array([1, 0, 1, 1])
    result = mcnemar_test(y_true, y_pred1, y_pred2, exact=False)
    # b+c = 1+1=2 < 25 → exact=True forced
    assert result["exact"] is True


def test_mcnemar_p_value_range():
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 100)
    y_pred1 = rng.integers(0, 2, 100)
    y_pred2 = np.ones(100, dtype=int)
    result = mcnemar_test(y_true, y_pred1, y_pred2)
    assert 0.0 <= result["p_value"] <= 1.0


def test_mcnemar_always_up_vs_random():
    """Always-up vs. random → b and c count specific disagreement patterns."""
    y_true = np.array([1, 1, 0, 0])
    y_pred1 = np.array([0, 1, 0, 1])   # random
    y_pred2 = np.ones(4, dtype=int)    # always-up

    result = mcnemar_test(y_true, y_pred1, y_pred2)
    # pred1 correct: [F,T,T,F]; pred2 correct: [T,T,F,F]
    # b = pred1 right & pred2 wrong = T&F = pos 2 → 1
    # c = pred2 right & pred1 wrong = pos 0 → 1
    assert result["b"] == 1
    assert result["c"] == 1


# ---------------------------------------------------------------------------
# Block bootstrap CI
# ---------------------------------------------------------------------------


def test_block_bootstrap_ci_zero_mean():
    """Series with known zero mean → CI should straddle zero."""
    rng = np.random.default_rng(3)
    d = rng.normal(0, 1, 500)
    result = block_bootstrap_ci(d, np.mean, n_boot=500, seed=42)
    assert result["lower"] < 0.0 < result["upper"]


def test_block_bootstrap_ci_keys():
    d = np.linspace(-1, 1, 100)
    result = block_bootstrap_ci(d, np.mean, n_boot=200, seed=0)
    assert set(result.keys()) == {"lower", "upper", "point_estimate", "block_size"}


def test_block_bootstrap_ci_point_estimate():
    d = np.array([2.0, 4.0, 6.0, 8.0])
    result = block_bootstrap_ci(d, np.mean, n_boot=100, seed=0)
    assert result["point_estimate"] == pytest.approx(5.0)


def test_block_bootstrap_ci_lower_le_upper():
    rng = np.random.default_rng(4)
    d = rng.normal(0, 1, 50)
    result = block_bootstrap_ci(d, np.mean, n_boot=300, seed=42)
    assert result["lower"] <= result["upper"]


def test_block_bootstrap_ci_default_block_size():
    T = 64
    d = np.zeros(T)
    result = block_bootstrap_ci(d, np.mean, n_boot=10, seed=0)
    assert result["block_size"] == max(1, int(T ** (1 / 3)))


def test_block_bootstrap_ci_positive_mean():
    """All-positive series → CI should have positive lower bound at high n_boot."""
    d = np.ones(200) * 5.0
    result = block_bootstrap_ci(d, np.mean, n_boot=1000, seed=42)
    assert result["lower"] > 0.0


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------


def test_dm_test_equal_losses():
    """When both models have identical losses, DM stat ≈ 0, p-value ≈ 1."""
    rng = np.random.default_rng(5)
    losses = rng.exponential(1.0, 200)
    result = diebold_mariano_test(losses, losses, h=1)
    assert abs(result["dm_stat"]) < 1e-10
    assert result["p_value"] == pytest.approx(1.0, abs=1e-6)


def test_dm_test_model2_better():
    """Model 2 consistently lower loss → negative DM stat."""
    rng = np.random.default_rng(6)
    base = rng.exponential(1.0, 300)
    loss1 = base + 0.5   # model 1 worse
    loss2 = base          # model 2 better
    result = diebold_mariano_test(loss1, loss2, h=1)
    assert result["dm_stat"] > 0.0   # d = loss1-loss2 > 0 → stat > 0


def test_dm_test_keys():
    rng = np.random.default_rng(7)
    loss1 = rng.exponential(1, 100)
    loss2 = rng.exponential(1, 100)
    result = diebold_mariano_test(loss1, loss2, h=1)
    assert set(result.keys()) == {
        "dm_stat", "p_value", "mean_diff", "hln_correction", "n_lags"
    }


def test_dm_test_p_value_range():
    rng = np.random.default_rng(8)
    loss1 = rng.exponential(1, 100)
    loss2 = rng.exponential(1, 100)
    result = diebold_mariano_test(loss1, loss2, h=4)
    assert 0.0 <= result["p_value"] <= 1.0


def test_dm_test_minimum_observations():
    """Fewer than 2 observations raises ValueError."""
    with pytest.raises(ValueError, match="At least 2"):
        diebold_mariano_test(np.array([1.0]), np.array([2.0]), h=1)


def test_dm_test_hln_flag():
    rng = np.random.default_rng(9)
    loss1 = rng.exponential(1, 50)
    loss2 = rng.exponential(1, 50)
    r_hln = diebold_mariano_test(loss1, loss2, h=1, use_hln=True)
    r_no_hln = diebold_mariano_test(loss1, loss2, h=1, use_hln=False)
    assert r_hln["hln_correction"] is True
    assert r_no_hln["hln_correction"] is False
    # Statistics differ when HLN correction is applied
    assert r_hln["dm_stat"] != r_no_hln["dm_stat"]


def test_dm_test_lag_selection():
    """n_lags = min(h-1, floor(1.5 * T^(1/3))) confirmed in result."""
    T = 100
    h = 8
    rng = np.random.default_rng(10)
    loss1 = rng.exponential(1, T)
    loss2 = rng.exponential(1, T)
    result = diebold_mariano_test(loss1, loss2, h=h)
    expected_lags = min(h - 1, int(1.5 * T ** (1.0 / 3.0)))
    assert result["n_lags"] == expected_lags


def test_dm_test_h1_lag_zero():
    """For h=1, n_lags = min(0, ...) = 0."""
    rng = np.random.default_rng(11)
    loss1 = rng.exponential(1, 80)
    loss2 = rng.exponential(1, 80)
    result = diebold_mariano_test(loss1, loss2, h=1)
    assert result["n_lags"] == 0


# ---------------------------------------------------------------------------
# FDR correction
# ---------------------------------------------------------------------------


def test_fdr_correction_all_large_p():
    """All p-values > 0.5 → none rejected at q=0.05."""
    p_values = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    result = fdr_correction(p_values, alpha=0.05)
    assert not any(result["rejected"])


def test_fdr_correction_all_tiny_p():
    """All p-values near 0 → all rejected at q=0.05."""
    p_values = np.array([1e-10, 1e-9, 1e-8, 1e-7])
    result = fdr_correction(p_values, alpha=0.05)
    assert all(result["rejected"])


def test_fdr_correction_keys():
    result = fdr_correction(np.array([0.01, 0.5, 0.03]))
    assert set(result.keys()) == {"rejected", "corrected_p", "alpha"}


def test_fdr_correction_corrected_p_range():
    p_values = np.array([0.01, 0.04, 0.10, 0.50])
    result = fdr_correction(p_values)
    assert all(0.0 <= p <= 1.0 for p in result["corrected_p"])


def test_fdr_correction_alpha_stored():
    p_values = np.array([0.01, 0.5])
    result = fdr_correction(p_values, alpha=0.10)
    assert result["alpha"] == 0.10


def test_fdr_correction_monotonicity():
    """BH-adjusted p-values should be non-decreasing after sorting raw p."""
    p_values = np.array([0.001, 0.01, 0.05, 0.15, 0.50])
    result = fdr_correction(p_values)
    corrected = result["corrected_p"]
    assert all(corrected[i] <= corrected[i + 1] for i in range(len(corrected) - 1))
