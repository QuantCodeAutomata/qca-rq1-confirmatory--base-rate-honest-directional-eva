"""Download adjusted close price data via the Massive API and create frozen artifacts.

Usage
-----
    python data/download_data.py --universe nasdaq100 --start 2005-01-01 --end 2026-01-01
    python data/download_data.py --universe sp500 --start 2005-01-01 --end 2026-01-01

The resulting artifacts are stored under data/artifacts/ as pickle files with a
companion checksum file.  When an artifact already exists and its checksum
matches, the download is skipped unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import pickle
import time
from typing import Optional

import numpy as np
import pandas as pd

from data.universe import get_nasdaq100_universe, get_sp500_universe

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_DEFAULT_ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")


# ---------------------------------------------------------------------------
# Checksum helpers
# ---------------------------------------------------------------------------

def _compute_checksum(prices: pd.DataFrame) -> str:
    """SHA-256 checksum of a price DataFrame serialised as CSV bytes."""
    payload = prices.to_csv().encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _save_checksum(checksum: str, path: str) -> None:
    with open(path, "w") as fh:
        fh.write(checksum)


def _load_checksum(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return fh.read().strip()


# ---------------------------------------------------------------------------
# Massive API download
# ---------------------------------------------------------------------------

def _fetch_ticker_daily(
    ticker: str,
    start_date: str,
    end_date: str,
    client,
    retry: int = 3,
    sleep: float = 0.05,
) -> Optional[pd.Series]:
    """Fetch daily adjusted close prices for a single ticker via Massive API.

    Args:
        ticker: Stock/ETF symbol.
        start_date: Start date string YYYY-MM-DD (inclusive).
        end_date: End date string YYYY-MM-DD (inclusive).
        client: Massive RESTClient instance.
        retry: Number of retries on failure.
        sleep: Seconds to sleep between requests.

    Returns:
        pd.Series indexed by date with float close prices, or None on failure.
    """
    for attempt in range(retry):
        try:
            aggs = list(
                client.list_aggs(
                    ticker=ticker,
                    multiplier=1,
                    timespan="day",
                    from_=start_date,
                    to=end_date,
                    limit=50000,
                    adjusted=True,
                )
            )
            if not aggs:
                return None
            records = []
            for a in aggs:
                ts = getattr(a, "timestamp", None)
                close = getattr(a, "close", None)
                if ts is not None and close is not None:
                    # timestamp is in milliseconds since epoch
                    date = pd.Timestamp(ts, unit="ms").normalize()
                    records.append((date, float(close)))
            if not records:
                return None
            series = (
                pd.Series(dict(records), name=ticker)
                .sort_index()
                .astype(float)
            )
            # Deduplicate dates, keep last
            series = series[~series.index.duplicated(keep="last")]
            time.sleep(sleep)
            return series
        except Exception as exc:
            logger.warning("Attempt %d/%d failed for %s: %s", attempt + 1, retry, ticker, exc)
            time.sleep(sleep * (2 ** attempt))
    return None


def download_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    api_key: Optional[str] = None,
    batch_sleep: float = 0.0,
    max_tickers: Optional[int] = None,
) -> pd.DataFrame:
    """Download daily adjusted close prices for a list of tickers.

    Args:
        tickers: List of ticker symbols.
        start_date: Start date string YYYY-MM-DD.
        end_date: End date string YYYY-MM-DD.
        api_key: Massive API key (defaults to MASSIVE_API_KEY env var).
        batch_sleep: Extra sleep in seconds after each 50 tickers.
        max_tickers: If set, only download this many tickers (for testing).

    Returns:
        pd.DataFrame with DatetimeIndex and ticker columns. Missing values are NaN.
    """
    from massive import RESTClient  # type: ignore

    api_key = api_key or os.getenv("MASSIVE_API_KEY") or os.getenv("MASSIVE_TOKEN")
    if not api_key:
        raise EnvironmentError(
            "Massive API key not found. Set MASSIVE_API_KEY or MASSIVE_TOKEN env var."
        )

    client = RESTClient(api_key=api_key)

    if max_tickers is not None:
        tickers = tickers[:max_tickers]

    all_series: dict[str, pd.Series] = {}
    n = len(tickers)
    for i, ticker in enumerate(tickers):
        logger.info("Downloading %s (%d/%d) ...", ticker, i + 1, n)
        series = _fetch_ticker_daily(ticker, start_date, end_date, client)
        if series is not None and len(series) > 0:
            all_series[ticker] = series
        else:
            logger.warning("No data returned for %s — skipping.", ticker)
        if (i + 1) % 50 == 0 and batch_sleep > 0:
            time.sleep(batch_sleep)

    if not all_series:
        raise ValueError("No data downloaded for any ticker.")

    prices = pd.DataFrame(all_series)
    prices.index = pd.to_datetime(prices.index)
    prices.sort_index(inplace=True)

    # Forward-fill small gaps (≤ 5 days) typical for holidays/suspended trading
    prices.ffill(limit=5, inplace=True)

    logger.info(
        "Downloaded %d tickers with %d dates (%s → %s)",
        len(prices.columns), len(prices),
        prices.index[0].date(), prices.index[-1].date(),
    )
    return prices


# ---------------------------------------------------------------------------
# Artifact construction
# ---------------------------------------------------------------------------

def create_artifact(
    universe_name: str,
    start_date: str = "2005-01-01",
    end_date: str = "2026-01-01",
    artifact_dir: str = _DEFAULT_ARTIFACT_DIR,
    api_key: Optional[str] = None,
    max_tickers: Optional[int] = None,
) -> dict:
    """Download data and create a frozen artifact for the given universe.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'``.
        start_date: First date (inclusive) for the price history.
        end_date: Last date (inclusive, clipped to today) for the price history.
        artifact_dir: Directory to save the artifact pickle.
        api_key: Massive API key.
        max_tickers: Limit number of tickers (useful for development).

    Returns:
        Artifact dict with keys ``'prices'``, ``'sectors'``, ``'tickers'``,
        ``'universe'``, ``'checksum'``, ``'etfs'``, ``'etf_sectors'``.
    """
    if universe_name == "nasdaq100":
        univ = get_nasdaq100_universe()
        all_tickers = univ["stocks"] + univ["etf"]
        sector_map = dict(univ["sector_map"])
        etfs = univ["etf"]
        etf_sectors = univ["etf_sector_map"]
    elif universe_name == "sp500":
        univ = get_sp500_universe()
        all_tickers = univ["stocks"] + univ["etfs"]
        sector_map = dict(univ["sector_map"])
        etfs = univ["etfs"]
        etf_sectors = univ["etf_sector_map"]
    else:
        raise ValueError(f"Unknown universe: {universe_name!r}")

    prices = download_prices(
        all_tickers, start_date, end_date,
        api_key=api_key, max_tickers=max_tickers,
    )

    # Only keep tickers that have enough data (at least 600 trading days)
    min_obs = 600
    valid_cols = [c for c in prices.columns if prices[c].notna().sum() >= min_obs]
    prices = prices[valid_cols]
    logger.info("Retained %d tickers with ≥%d observations.", len(valid_cols), min_obs)

    # Update sector_map to only include downloaded tickers
    sector_map = {t: sector_map.get(t, "Unknown") for t in valid_cols if t in sector_map}
    # ETF sector map
    etf_sector_map = {t: etf_sectors.get(t, "N/A") for t in valid_cols if t in (etfs or [])}

    checksum = _compute_checksum(prices)

    artifact = {
        "prices": prices,
        "sectors": sector_map,
        "tickers": sorted(valid_cols),
        "universe": universe_name,
        "checksum": checksum,
        "etfs": [t for t in (etfs or []) if t in valid_cols],
        "etf_sectors": etf_sector_map,
        "start_date": start_date,
        "end_date": end_date,
    }

    os.makedirs(artifact_dir, exist_ok=True)
    artifact_path = os.path.join(artifact_dir, f"{universe_name}_artifact.pkl")
    checksum_path = os.path.join(artifact_dir, f"{universe_name}_checksum.txt")

    with open(artifact_path, "wb") as fh:
        pickle.dump(artifact, fh)
    _save_checksum(checksum, checksum_path)

    logger.info("Artifact saved to %s (checksum: %s)", artifact_path, checksum[:16] + "...")
    return artifact


def load_artifact(
    universe_name: str,
    artifact_dir: str = _DEFAULT_ARTIFACT_DIR,
) -> dict:
    """Load a frozen artifact and verify its checksum.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'``.
        artifact_dir: Directory containing the artifact pickle.

    Returns:
        Artifact dict.

    Raises:
        FileNotFoundError: If artifact file does not exist.
        ValueError: If checksum verification fails.
    """
    artifact_path = os.path.join(artifact_dir, f"{universe_name}_artifact.pkl")
    checksum_path = os.path.join(artifact_dir, f"{universe_name}_checksum.txt")

    if not os.path.exists(artifact_path):
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")

    with open(artifact_path, "rb") as fh:
        artifact = pickle.load(fh)

    stored_checksum = _load_checksum(checksum_path) or artifact.get("checksum", "")
    computed = _compute_checksum(artifact["prices"])

    if stored_checksum and stored_checksum != computed:
        raise ValueError(
            f"Checksum mismatch for '{universe_name}' — artifact may be corrupted.\n"
            f"  Stored:   {stored_checksum}\n"
            f"  Computed: {computed}"
        )

    return artifact


def create_or_load_artifact(
    universe_name: str,
    start_date: str = "2005-01-01",
    end_date: str = "2026-01-01",
    artifact_dir: str = _DEFAULT_ARTIFACT_DIR,
    api_key: Optional[str] = None,
    force_download: bool = False,
) -> dict:
    """Load an existing artifact or create one by downloading from Massive API.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'``.
        start_date: Start date for download if creating.
        end_date: End date for download if creating.
        artifact_dir: Artifact directory.
        api_key: Massive API key.
        force_download: If True, always re-download even if artifact exists.

    Returns:
        Artifact dict.
    """
    artifact_path = os.path.join(artifact_dir, f"{universe_name}_artifact.pkl")

    if not force_download and os.path.exists(artifact_path):
        try:
            return load_artifact(universe_name, artifact_dir)
        except ValueError as exc:
            logger.warning("Checksum failed for existing artifact: %s — re-downloading.", exc)

    return create_artifact(
        universe_name, start_date, end_date,
        artifact_dir=artifact_dir, api_key=api_key,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download price data and create frozen artifacts.")
    parser.add_argument("--universe", choices=["nasdaq100", "sp500", "both"], default="both")
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--artifact-dir", default=_DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download even if artifact exists.")
    parser.add_argument("--max-tickers", type=int, default=None,
                        help="Limit to N tickers per universe (for testing).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    universes = ["nasdaq100", "sp500"] if args.universe == "both" else [args.universe]
    for univ in universes:
        logger.info("Processing universe: %s", univ)
        create_artifact(
            univ,
            start_date=args.start,
            end_date=args.end,
            artifact_dir=args.artifact_dir,
            max_tickers=args.max_tickers,
        )
