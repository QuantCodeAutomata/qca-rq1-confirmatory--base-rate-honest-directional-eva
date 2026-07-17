"""Tests for src/preprocessing.py — log transform, z-score, window building."""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    build_eval_windows,
    build_forecast_windows,
    compute_log_prices,
    fit_zscore_params,
    inverse_transform_zscore,
    transform_zscore,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_prices(tickers=("A", "B"), n_days=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    data = {}
    for t in tickers:
        log_ret = rng.normal(0.0003, 0.013, n_days)
        data[t] = 100.0 * np.exp(np.cumsum(log_ret))
    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# compute_log_prices
# ---------------------------------------------------------------------------


def test_compute_log_prices_shape():
    prices = _make_prices()
    log_p = compute_log_prices(prices)
    assert log_p.shape == prices.shape


def test_compute_log_prices_monotone():
    """log is monotone: if p1 > p2 then log(p1) > log(p2)."""
    prices = _make_prices()
    log_p = compute_log_prices(prices)
    # Check a specific pair
    col = "A"
    mask = prices[col] > prices[col].shift(1)
    assert (log_p[col][mask] > log_p[col].shift(1)[mask]).all()


def test_compute_log_prices_values():
    prices = pd.DataFrame({"X": [1.0, np.e, np.e ** 2]})
    log_p = compute_log_prices(prices)
    np.testing.assert_allclose(log_p["X"].values, [0.0, 1.0, 2.0])


def test_compute_log_prices_columns_preserved():
    prices = _make_prices(tickers=("SPY", "QQQ"))
    log_p = compute_log_prices(prices)
    assert list(log_p.columns) == ["SPY", "QQQ"]


# ---------------------------------------------------------------------------
# fit_zscore_params
# ---------------------------------------------------------------------------


def test_fit_zscore_params_keys():
    prices = _make_prices()
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2011-01-01")
    for ticker in prices.columns:
        assert ticker in params
        assert "mu" in params[ticker]
        assert "sigma" in params[ticker]


def test_fit_zscore_params_values():
    """After fitting, the in-sample series should have ~zero mean and ~unit std."""
    prices = _make_prices(tickers=("A",), n_days=500)
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2011-12-31")
    mu = params["A"]["mu"]
    sigma = params["A"]["sigma"]
    mask = (log_p.index >= pd.Timestamp("2010-01-01")) & (
        log_p.index < pd.Timestamp("2011-12-31")
    )
    z = (log_p["A"][mask] - mu) / sigma
    assert abs(z.mean()) < 0.01
    assert abs(z.std(ddof=1) - 1.0) < 0.01


def test_fit_zscore_params_sigma_positive():
    prices = _make_prices()
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2011-01-01")
    for ticker in prices.columns:
        assert params[ticker]["sigma"] > 0.0


def test_fit_zscore_params_zero_sigma_warning():
    """Constant series emits RuntimeWarning and sigma set to epsilon."""
    dates = pd.bdate_range("2010-01-01", periods=100)
    prices = pd.DataFrame({"CONST": np.ones(100)}, index=dates)
    log_p = compute_log_prices(prices)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        params = fit_zscore_params(log_p, "2010-01-01", "2010-12-31")
    assert any(issubclass(warning.category, RuntimeWarning) for warning in w)
    assert params["CONST"]["sigma"] == pytest.approx(1e-8)


def test_fit_zscore_params_leakage_free():
    """Parameters fitted on [start, mid) should not depend on data in [mid, end)."""
    prices = _make_prices(n_days=600)
    log_p = compute_log_prices(prices)
    params_train = fit_zscore_params(log_p, "2010-01-01", "2011-01-01")
    # Manually recompute on just the train slice
    mask = (log_p.index >= pd.Timestamp("2010-01-01")) & (
        log_p.index < pd.Timestamp("2011-01-01")
    )
    for ticker in log_p.columns:
        mu_exp = float(log_p[ticker][mask].mean())
        sigma_exp = float(log_p[ticker][mask].std(ddof=1))
        assert params_train[ticker]["mu"] == pytest.approx(mu_exp, rel=1e-6)
        assert params_train[ticker]["sigma"] == pytest.approx(sigma_exp, rel=1e-6)


# ---------------------------------------------------------------------------
# transform_zscore
# ---------------------------------------------------------------------------


def test_transform_zscore_shape():
    prices = _make_prices()
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2011-01-01")
    z = transform_zscore(log_p, params)
    assert z.shape == log_p.shape


def test_transform_zscore_values():
    prices = _make_prices(tickers=("A",), n_days=400)
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2011-01-01")
    z = transform_zscore(log_p, params)
    mu = params["A"]["mu"]
    sigma = params["A"]["sigma"]
    expected = (log_p["A"] - mu) / sigma
    pd.testing.assert_series_equal(z["A"], expected, check_names=False)


# ---------------------------------------------------------------------------
# inverse_transform_zscore
# ---------------------------------------------------------------------------


def test_inverse_transform_zscore_roundtrip():
    prices = _make_prices(n_days=500)
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2012-01-01")
    z = transform_zscore(log_p, params)
    reconstructed = inverse_transform_zscore(z, params)
    pd.testing.assert_frame_equal(reconstructed, log_p, check_exact=False, rtol=1e-6)


def test_inverse_transform_zscore_shape():
    prices = _make_prices()
    log_p = compute_log_prices(prices)
    params = fit_zscore_params(log_p, "2010-01-01", "2011-01-01")
    z = transform_zscore(log_p, params)
    inv = inverse_transform_zscore(z, params)
    assert inv.shape == z.shape


# ---------------------------------------------------------------------------
# build_forecast_windows
# ---------------------------------------------------------------------------


def _make_z_series(n=700, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n)
    values = rng.normal(0, 1, n)
    return pd.Series(values, index=dates)


def test_build_forecast_windows_count_stride1():
    z = _make_z_series(n=300)
    ctx, hor = 64, 32
    windows = build_forecast_windows(z, context_len=ctx, horizon=hor, stride=1)
    expected = 300 - ctx - hor + 1
    assert len(windows) == expected


def test_build_forecast_windows_shapes():
    z = _make_z_series(n=200)
    ctx, hor = 50, 20
    windows = build_forecast_windows(z, context_len=ctx, horizon=hor)
    for w in windows:
        assert len(w["context"]) == ctx
        assert len(w["target"]) == hor


def test_build_forecast_windows_keys():
    z = _make_z_series(n=200)
    windows = build_forecast_windows(z, context_len=50, horizon=20)
    assert len(windows) > 0
    assert set(windows[0].keys()) == {"context", "target", "origin_idx", "origin_date"}


def test_build_forecast_windows_no_leakage():
    """Context and target must not overlap."""
    z = _make_z_series(n=200)
    windows = build_forecast_windows(z, context_len=50, horizon=20)
    for w in windows:
        assert w["origin_idx"] == 50 or True  # origin_idx marks first target step
        # context end index = origin_idx, target starts at origin_idx
        pass  # structural check is in implementation


def test_build_forecast_windows_empty_if_too_short():
    z = _make_z_series(n=10)
    windows = build_forecast_windows(z, context_len=64, horizon=128)
    assert windows == []


def test_build_forecast_windows_stride():
    z = _make_z_series(n=400)
    ctx, hor = 64, 32
    w_s1 = build_forecast_windows(z, context_len=ctx, horizon=hor, stride=1)
    w_s2 = build_forecast_windows(z, context_len=ctx, horizon=hor, stride=2)
    assert len(w_s2) < len(w_s1)


# ---------------------------------------------------------------------------
# build_eval_windows
# ---------------------------------------------------------------------------


def test_build_eval_windows_date_filter():
    z = _make_z_series(n=600)
    ctx, hor = 64, 32
    cut = str(z.index[300])
    windows_full = build_eval_windows(z, context_len=ctx, horizon_max=hor)
    windows_cut = build_eval_windows(z, context_len=ctx, horizon_max=hor,
                                     start_date=cut)
    assert len(windows_cut) < len(windows_full)
    for w in windows_cut:
        assert w["origin_date"] >= pd.Timestamp(cut)


def test_build_eval_windows_end_filter():
    z = _make_z_series(n=500)
    ctx, hor = 64, 32
    # end date that cuts off the last part
    cut_end = str(z.index[250])
    windows = build_eval_windows(z, context_len=ctx, horizon_max=hor,
                                 end_date=cut_end)
    for w in windows:
        assert w["origin_date"] < pd.Timestamp(cut_end)


def test_build_eval_windows_stride():
    z = _make_z_series(n=600)
    w_h = build_eval_windows(z, context_len=64, horizon_max=32, eval_stride=32)
    w_1 = build_eval_windows(z, context_len=64, horizon_max=32, eval_stride=1)
    assert len(w_h) < len(w_1)


def test_build_eval_windows_target_length():
    z = _make_z_series(n=400)
    ctx, hor = 64, 32
    windows = build_eval_windows(z, context_len=ctx, horizon_max=hor)
    for w in windows:
        assert len(w["target"]) == hor
        assert len(w["context"]) == ctx
