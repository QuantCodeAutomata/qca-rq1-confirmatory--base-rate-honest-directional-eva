"""Tests for data/loader.py — artifact generation, normalization, windows, splits."""

import numpy as np
import pandas as pd
import pytest

from data.loader import (
    build_windows,
    compute_naive_mae_per_ticker,
    fit_normalization,
    generate_synthetic_artifact,
    make_seen_holdout_split,
)


# ---------------------------------------------------------------------------
# generate_synthetic_artifact
# ---------------------------------------------------------------------------


def test_generate_synthetic_artifact_keys():
    artifact = generate_synthetic_artifact("custom", n_tickers=10, seed=0)
    required = {"prices", "sectors", "tickers", "universe", "checksum", "etfs"}
    assert required.issubset(artifact.keys())


def test_generate_synthetic_artifact_prices_shape():
    artifact = generate_synthetic_artifact("custom", n_tickers=5, seed=0)
    prices = artifact["prices"]
    assert isinstance(prices, pd.DataFrame)
    assert not prices.empty


def test_generate_synthetic_artifact_positive_prices():
    artifact = generate_synthetic_artifact("custom", n_tickers=8, seed=42)
    assert (artifact["prices"] > 0).all().all()


def test_generate_synthetic_artifact_checksum_type():
    artifact = generate_synthetic_artifact("custom", n_tickers=5, seed=0)
    assert isinstance(artifact["checksum"], str)
    assert len(artifact["checksum"]) == 64  # SHA-256 hex


def test_generate_synthetic_artifact_reproducible():
    a1 = generate_synthetic_artifact("custom", n_tickers=5, seed=7)
    a2 = generate_synthetic_artifact("custom", n_tickers=5, seed=7)
    pd.testing.assert_frame_equal(a1["prices"], a2["prices"])


def test_generate_synthetic_artifact_different_seeds():
    a1 = generate_synthetic_artifact("custom", n_tickers=5, seed=1)
    a2 = generate_synthetic_artifact("custom", n_tickers=5, seed=2)
    # Price DataFrames should differ
    assert not a1["prices"].equals(a2["prices"])


# ---------------------------------------------------------------------------
# make_seen_holdout_split
# ---------------------------------------------------------------------------


def _make_tickers(n: int, prefix="T") -> list:
    return [f"{prefix}{i:03d}" for i in range(n)]


def test_make_seen_holdout_split_no_overlap():
    tickers = _make_tickers(20)
    seen, holdout = make_seen_holdout_split(tickers, holdout_fraction=0.2, seed=42)
    assert set(seen).isdisjoint(set(holdout))


def test_make_seen_holdout_split_union():
    tickers = _make_tickers(20)
    seen, holdout = make_seen_holdout_split(tickers, holdout_fraction=0.2, seed=42)
    assert set(seen) | set(holdout) == set(tickers)


def test_make_seen_holdout_split_fraction():
    tickers = _make_tickers(50)
    seen, holdout = make_seen_holdout_split(tickers, holdout_fraction=0.2, seed=42)
    assert 9 <= len(holdout) <= 11  # ~20%


def test_make_seen_holdout_split_deterministic():
    tickers = _make_tickers(30)
    seen1, h1 = make_seen_holdout_split(tickers, seed=42)
    seen2, h2 = make_seen_holdout_split(tickers, seed=42)
    assert seen1 == seen2
    assert h1 == h2


def test_make_seen_holdout_split_caps():
    tickers = _make_tickers(40)
    seen, holdout = make_seen_holdout_split(
        tickers, holdout_fraction=0.2, n_seen_cap=10, n_holdout_cap=3, seed=0
    )
    assert len(seen) <= 10
    assert len(holdout) <= 3


def test_make_seen_holdout_split_etf_excluded():
    tickers = _make_tickers(20)
    etfs = {"T000", "T001"}
    seen, holdout = make_seen_holdout_split(tickers, etf_set=etfs, seed=42)
    for etf in etfs:
        assert etf not in seen
        assert etf not in holdout


def test_make_seen_holdout_split_stratified():
    tickers = _make_tickers(40)
    sectors = {t: ("A" if int(t[1:]) < 20 else "B") for t in tickers}
    seen, holdout = make_seen_holdout_split(
        tickers, holdout_fraction=0.2, sectors=sectors, seed=42
    )
    # Both splits should contain tickers from both sectors
    seen_sectors = {sectors[t] for t in seen}
    holdout_sectors = {sectors[t] for t in holdout}
    assert "A" in seen_sectors and "B" in seen_sectors
    assert "A" in holdout_sectors and "B" in holdout_sectors


def test_make_seen_holdout_split_returns_sorted():
    tickers = _make_tickers(20)
    seen, holdout = make_seen_holdout_split(tickers, seed=42)
    assert seen == sorted(seen)
    assert holdout == sorted(holdout)


# ---------------------------------------------------------------------------
# fit_normalization
# ---------------------------------------------------------------------------


def _synthetic_prices(n: int = 300, tickers=("A", "B"), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, n))) for t in tickers},
        index=dates,
    )


def test_fit_normalization_keys():
    prices = _synthetic_prices()
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    for ticker in prices.columns:
        assert ticker in params


def test_fit_normalization_sigma_positive():
    prices = _synthetic_prices()
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-06-01")
    for ticker in prices.columns:
        assert params[ticker]["sigma"] > 0.0


def test_fit_normalization_missing_ticker_skipped():
    prices = _synthetic_prices(tickers=("A",))
    params = fit_normalization(
        prices, tickers=["A", "NONEXISTENT"], train_end_date="2011-01-01"
    )
    assert "A" in params
    assert "NONEXISTENT" not in params


# ---------------------------------------------------------------------------
# build_windows
# ---------------------------------------------------------------------------


def test_build_windows_returns_list():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    windows = build_windows(
        prices,
        list(prices.columns),
        params,
        start_date="2011-01-01",
        end_date="2013-01-01",
        context_len=64,
        target_len=32,
        stride=32,
    )
    assert isinstance(windows, list)


def test_build_windows_keys():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    windows = build_windows(
        prices, list(prices.columns), params,
        start_date="2011-01-01", end_date="2014-01-01",
        context_len=64, target_len=32, stride=32
    )
    if windows:
        required = {"ticker", "origin_date", "context", "target", "price_at_origin"}
        assert required.issubset(windows[0].keys())


def test_build_windows_context_target_length():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    ctx_len, tgt_len = 64, 32
    windows = build_windows(
        prices, list(prices.columns), params,
        start_date="2011-01-01", end_date="2014-01-01",
        context_len=ctx_len, target_len=tgt_len, stride=32
    )
    for w in windows:
        assert len(w["context"]) == ctx_len
        assert len(w["target"]) == tgt_len


def test_build_windows_price_at_origin_positive():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    windows = build_windows(
        prices, list(prices.columns), params,
        start_date="2011-01-01", end_date="2013-01-01",
        context_len=64, target_len=32, stride=32
    )
    for w in windows:
        assert w["price_at_origin"] > 0.0


def test_build_windows_max_windows_cap():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    windows = build_windows(
        prices, list(prices.columns), params,
        start_date="2011-01-01", end_date="2014-01-01",
        context_len=64, target_len=32, stride=1,
        max_windows_per_ticker=5
    )
    counts = {}
    for w in windows:
        counts[w["ticker"]] = counts.get(w["ticker"], 0) + 1
    for t, cnt in counts.items():
        assert cnt <= 5


def test_build_windows_empty_for_no_tickers():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    windows = build_windows(
        prices, [], params,
        start_date="2011-01-01", end_date="2013-01-01",
    )
    assert windows == []


# ---------------------------------------------------------------------------
# compute_naive_mae_per_ticker
# ---------------------------------------------------------------------------


def test_compute_naive_mae_per_ticker_positive():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    naive_maes = compute_naive_mae_per_ticker(
        prices, list(prices.columns), params, train_end_date="2011-01-01"
    )
    for t, v in naive_maes.items():
        assert v > 0.0


def test_compute_naive_mae_per_ticker_keys():
    prices = _synthetic_prices(n=600)
    params = fit_normalization(prices, list(prices.columns), train_end_date="2011-01-01")
    naive_maes = compute_naive_mae_per_ticker(
        prices, list(prices.columns), params, train_end_date="2011-01-01"
    )
    assert set(naive_maes.keys()) == set(prices.columns)


def test_compute_naive_mae_per_ticker_empty_tickers():
    prices = _synthetic_prices(n=600)
    params = {}
    naive_maes = compute_naive_mae_per_ticker(prices, [], params, "2011-01-01")
    assert naive_maes == {}
