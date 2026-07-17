"""Data loading, synthetic generation, normalization, and window construction.

Provides :func:`load_artifact` as the primary entry point.  When a real
artifact is absent the module auto-generates synthetic GBM price data and
caches it so that all five experiments can run without external data.

The synthetic artifacts use real ticker symbols from the universe module and
span 2005-01-01 to 2026-01-01 to match the paper's date requirements.
"""

import hashlib
import os
import pickle
import warnings

import numpy as np
import pandas as pd

from src.metrics import compute_naive_mae
from src.preprocessing import (
    build_eval_windows,
    compute_log_prices,
    fit_zscore_params,
    transform_zscore,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SECTORS = [
    "Technology",
    "Health Care",
    "Financials",
    "Consumer Discretionary",
    "Communication Services",
    "Industrials",
    "Consumer Staples",
    "Energy",
    "Utilities",
    "Real Estate",
    "Materials",
]

_DATA_START = "2005-01-01"
_DATA_END = "2025-12-31"
_CONTEXT_LEN = 64
_TARGET_LEN = 128
_EVAL_STRIDE = 21   # ~monthly


# ---------------------------------------------------------------------------
# Checksum helpers
# ---------------------------------------------------------------------------


def _compute_prices_checksum(prices: pd.DataFrame) -> str:
    """SHA-256 hash of the price DataFrame serialised as CSV."""
    payload = prices.to_csv().encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------


def generate_synthetic_artifact(
    universe_name: str,
    n_tickers: int = 30,
    start_date: str = _DATA_START,
    end_date: str = _DATA_END,
    seed: int = 42,
) -> dict:
    """Generate a synthetic price artifact using geometric Brownian motion.

    Uses real ticker symbols from the universe module when available,
    falling back to synthetic placeholders.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'`` (or custom).
        n_tickers: Number of tickers to create (overridden by universe size).
        start_date: First business day of price history (inclusive).
        end_date: Last business day of price history (inclusive).
        seed: NumPy random seed for reproducibility.

    Returns:
        Artifact dict with keys:
            - ``'prices'``: pd.DataFrame (index=bdate_range, columns=tickers)
            - ``'sectors'``: {ticker: sector_name}
            - ``'tickers'``: sorted list of ticker strings
            - ``'universe'``: ``universe_name``
            - ``'checksum'``: SHA-256 of the prices DataFrame
            - ``'etfs'``: list of ETF tickers
            - ``'etf_sectors'``: {ETF ticker: sector}
    """
    # Try to load real ticker lists from universe module
    try:
        from data.universe import get_nasdaq100_universe, get_sp500_universe
        if universe_name == "nasdaq100":
            univ = get_nasdaq100_universe()
            all_tickers = univ["stocks"] + univ["etf"]
            sector_map = dict(univ["sector_map"])
            etfs = univ["etf"]
            etf_sector_map = univ["etf_sector_map"]
        elif universe_name == "sp500":
            univ = get_sp500_universe()
            all_tickers = univ["stocks"] + univ["etfs"]
            sector_map = dict(univ["sector_map"])
            etfs = univ["etfs"]
            etf_sector_map = univ["etf_sector_map"]
        else:
            raise ValueError(f"Unknown universe: {universe_name}")
    except Exception:
        # Fallback: synthetic placeholders
        prefix = universe_name[:3].upper()
        all_tickers = [f"{prefix}{i:03d}" for i in range(n_tickers)]
        sector_map = {t: SECTORS[i % len(SECTORS)] for i, t in enumerate(all_tickers)}
        etfs = []
        etf_sector_map = {}

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n_days = len(dates)

    # GBM parameters — calibrated to realistic equity statistics
    # Drift: ~8% per year annualised; vol: ~20% per year
    mu_daily = 0.0003      # drift ≈ 7.5 % per year
    sigma_base = 0.013     # base vol ≈ 20 % per year

    # Per-ticker heterogeneity in vol and drift
    ticker_mu = rng.uniform(-0.0001, 0.0008, size=len(all_tickers))
    ticker_sigma = rng.uniform(0.008, 0.025, size=len(all_tickers))
    initial_prices = rng.uniform(10.0, 500.0, size=len(all_tickers))

    prices_data: dict = {}
    for i, ticker in enumerate(all_tickers):
        log_returns = rng.normal(ticker_mu[i], ticker_sigma[i], size=n_days)
        log_prices = np.log(initial_prices[i]) + np.cumsum(log_returns)
        prices_data[ticker] = np.exp(log_prices)

    prices = pd.DataFrame(prices_data, index=dates)
    # sectors dict covers only non-ETF tickers
    sectors = {t: sector_map.get(t, SECTORS[i % len(SECTORS)])
               for i, t in enumerate(all_tickers) if t not in set(etfs)}
    checksum = _compute_prices_checksum(prices)

    return {
        "prices": prices,
        "sectors": sectors,
        "tickers": sorted(all_tickers),
        "universe": universe_name,
        "checksum": checksum,
        "etfs": etfs,
        "etf_sectors": etf_sector_map,
        "start_date": start_date,
        "end_date": end_date,
    }


# ---------------------------------------------------------------------------
# Artifact I/O
# ---------------------------------------------------------------------------


def load_artifact(artifact_dir: str, universe_name: str) -> dict:
    """Load a universe artifact from disk, generating synthetic data if absent.

    On a cache hit the stored checksum is verified to ensure the file has not
    been silently corrupted.  A mismatch raises :class:`ValueError`.

    Args:
        artifact_dir: Directory that contains ``{universe_name}_artifact.pkl``.
        universe_name: ``'nasdaq100'`` or ``'sp500'`` (or custom).

    Returns:
        Artifact dict — see :func:`generate_synthetic_artifact`.

    Raises:
        ValueError: If the stored and computed checksums differ.
    """
    path = os.path.join(artifact_dir, f"{universe_name}_artifact.pkl")

    if os.path.exists(path):
        with open(path, "rb") as fh:
            artifact = pickle.load(fh)
        stored = artifact.get("checksum", "")
        computed = _compute_prices_checksum(artifact["prices"])
        if stored and stored != computed:
            raise ValueError(
                f"Checksum mismatch for artifact '{universe_name}' at {path}. "
                "The file may be corrupted."
            )
        return artifact

    warnings.warn(
        f"Artifact '{universe_name}' not found at {path}; "
        "generating synthetic GBM data for testing.",
        RuntimeWarning,
        stacklevel=2,
    )
    n_tickers = 30 if universe_name == "nasdaq100" else 50
    artifact = generate_synthetic_artifact(universe_name, n_tickers=n_tickers)
    os.makedirs(artifact_dir, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(artifact, fh)
    return artifact


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def fit_normalization(
    prices: pd.DataFrame,
    tickers: list,
    train_end_date: str,
    train_start_date: str = _DATA_START,
) -> dict:
    """Fit leakage-free log-price z-score parameters for each ticker.

    Parameters are fitted on [train_start_date, train_end_date) only.

    Args:
        prices: Raw price DataFrame (index=DatetimeIndex, columns=tickers).
        tickers: Tickers to include; must be columns of ``prices``.
        train_end_date: Exclusive upper bound of the fitting window.
        train_start_date: Inclusive lower bound of the fitting window.

    Returns:
        ``{ticker: {'mu': float, 'sigma': float}}``
    """
    avail = [t for t in tickers if t in prices.columns]
    log_prices = compute_log_prices(prices[avail])
    return fit_zscore_params(log_prices, start_date=train_start_date, end_date=train_end_date)


# ---------------------------------------------------------------------------
# Window construction
# ---------------------------------------------------------------------------


def build_windows(
    prices: pd.DataFrame,
    tickers: list,
    zscore_params: dict,
    start_date: str,
    end_date: str,
    context_len: int = _CONTEXT_LEN,
    target_len: int = _TARGET_LEN,
    stride: int = _EVAL_STRIDE,
    max_windows_per_ticker: int | None = None,
) -> list:
    """Build sliding context/target windows for a set of tickers.

    Windows whose origin_date falls outside ``[start_date, end_date)`` are
    discarded.  When ``max_windows_per_ticker`` is set, windows are uniformly
    sub-sampled to that count.

    Each returned window dict contains:
        - ``'ticker'``: str
        - ``'origin_date'``: str ISO timestamp of the **first target** observation
        - ``'context'``: np.ndarray of shape (context_len,) in z-score space
        - ``'target'``: np.ndarray of shape (target_len,) in z-score space
        - ``'price_at_origin'``: float — raw price at the **last context** date

    Args:
        prices: Raw price DataFrame.
        tickers: List of tickers to process.
        zscore_params: Pre-fitted parameters from :func:`fit_normalization`.
        start_date: Inclusive lower bound on window origin_date.
        end_date: Exclusive upper bound on window origin_date.
        context_len: Number of z-score steps in each context.
        target_len: Number of z-score steps in each target (= max horizon).
        stride: Step size in business days between successive window origins.
        max_windows_per_ticker: Cap on windows per ticker; ``None`` = no cap.

    Returns:
        List of window dicts.
    """
    avail = [t for t in tickers if t in prices.columns and t in zscore_params]
    if not avail:
        return []

    log_prices = compute_log_prices(prices[avail])
    z_prices = transform_zscore(log_prices, zscore_params)

    all_windows: list = []

    for ticker in avail:
        z_series: pd.Series = z_prices[ticker].dropna()
        z_index = z_series.index

        raw_windows = build_eval_windows(
            z_series,
            context_len=context_len,
            horizon_max=target_len,
            eval_stride=stride,
            start_date=start_date,
            end_date=end_date,
        )

        if max_windows_per_ticker and len(raw_windows) > max_windows_per_ticker:
            idx_sel = np.round(
                np.linspace(0, len(raw_windows) - 1, max_windows_per_ticker)
            ).astype(int)
            raw_windows = [raw_windows[i] for i in idx_sel]

        for w in raw_windows:
            ctx_end = w["origin_idx"]  # index of first target obs in z_series
            if ctx_end == 0:
                continue
            last_ctx_date = z_index[ctx_end - 1]
            if last_ctx_date in prices.index:
                price_at_origin = float(prices[ticker].loc[last_ctx_date])
            else:
                price_at_origin = float("nan")

            all_windows.append(
                {
                    "ticker": ticker,
                    "origin_date": str(w["origin_date"]),
                    "context": w["context"],
                    "target": w["target"],
                    "price_at_origin": price_at_origin,
                }
            )

    return all_windows


# ---------------------------------------------------------------------------
# Naive MAE denominator for MASE
# ---------------------------------------------------------------------------


def compute_naive_mae_per_ticker(
    prices: pd.DataFrame,
    tickers: list,
    zscore_params: dict,
    train_end_date: str,
    train_start_date: str = _DATA_START,
) -> dict:
    """Compute the in-sample naive random-walk MAE for each ticker.

    The naive forecast is the previous-day z-score; the naive MAE is the mean
    absolute daily change of the z-score series over the training window.
    This scalar is used as the denominator in MASE.

    Args:
        prices: Raw price DataFrame.
        tickers: Tickers to compute.
        zscore_params: Pre-fitted parameters for z-score transform.
        train_end_date: Exclusive end of the in-sample training window.
        train_start_date: Inclusive start of the in-sample training window.

    Returns:
        ``{ticker: float}`` — naive MAE per ticker (lower-bounded at 1e-8).
    """
    avail = [t for t in tickers if t in prices.columns and t in zscore_params]
    if not avail:
        return {}

    log_prices = compute_log_prices(prices[avail])
    z_prices = transform_zscore(log_prices, zscore_params)

    naive_maes: dict = {}
    ts_start = pd.Timestamp(train_start_date)
    ts_end = pd.Timestamp(train_end_date)

    for ticker in avail:
        mask = (z_prices.index >= ts_start) & (z_prices.index < ts_end)
        series = z_prices[ticker].loc[mask].dropna().values
        if len(series) > 1:
            naive_maes[ticker] = max(compute_naive_mae(series), 1e-8)
        else:
            naive_maes[ticker] = 1e-8

    return naive_maes


# ---------------------------------------------------------------------------
# Ticker split helpers
# ---------------------------------------------------------------------------


def make_seen_holdout_split(
    tickers: list,
    holdout_fraction: float = 0.2,
    n_seen_cap: int | None = None,
    n_holdout_cap: int | None = None,
    seed: int = 42,
    sectors: dict | None = None,
    etf_set: set | None = None,
) -> tuple[list, list]:
    """Deterministically split tickers into seen (training) and holdout sets.

    When ``sectors`` is provided, the split is stratified within each sector
    so that sector diversity is preserved in both seen and holdout splits.
    ETF tickers (``etf_set``) are excluded from both splits.

    The split is fixed regardless of fold so that held-out tickers never
    appear in any training window.

    Args:
        tickers: Full universe stock ticker list (must not include ETFs).
        holdout_fraction: Fraction of tickers to hold out (default 0.2).
        n_seen_cap: Maximum number of seen tickers (``None`` = no cap).
        n_holdout_cap: Maximum number of holdout tickers (``None`` = no cap).
        seed: Seed for deterministic shuffling.
        sectors: Optional ``{ticker: sector_name}`` dict for stratified split.
        etf_set: Set of ETF tickers to exclude from both splits.

    Returns:
        ``(seen_tickers, holdout_tickers)`` — both sorted lists.
    """
    import math
    from collections import defaultdict

    # Exclude ETFs
    if etf_set:
        tickers = [t for t in tickers if t not in etf_set]

    rng = np.random.default_rng(seed)

    if sectors:
        # Stratified within-sector split
        sector_buckets: dict[str, list] = defaultdict(list)
        unassigned: list = []
        for t in tickers:
            if t in sectors:
                sector_buckets[sectors[t]].append(t)
            else:
                unassigned.append(t)

        seen_list: list = []
        holdout_list: list = []
        for sector in sorted(sector_buckets.keys()):
            bucket = sorted(sector_buckets[sector])
            rng.shuffle(bucket)
            n_ho = max(1, math.floor(len(bucket) * holdout_fraction))
            holdout_list.extend(bucket[:n_ho])
            seen_list.extend(bucket[n_ho:])
        seen_list.extend(sorted(unassigned))
    else:
        # Simple random split
        shuffled = sorted(tickers)
        rng.shuffle(shuffled)
        n_holdout = max(1, int(len(shuffled) * holdout_fraction))
        holdout_list = shuffled[:n_holdout]
        seen_list = shuffled[n_holdout:]

    if n_holdout_cap is not None:
        holdout_list = holdout_list[:n_holdout_cap]
    if n_seen_cap is not None:
        seen_list = seen_list[:n_seen_cap]

    return sorted(seen_list), sorted(holdout_list)
