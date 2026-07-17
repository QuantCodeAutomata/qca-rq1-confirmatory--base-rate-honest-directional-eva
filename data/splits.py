"""Seen / holdout ticker splits and expanding walk-forward fold definitions.

The split is stratified within each sector to preserve sector diversity.
The split is fixed across all folds once generated with the given seed.
ETF anchors are never eligible for holdout.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Walk-forward fold definitions (half-open date intervals)
# ---------------------------------------------------------------------------

FOLD_DEFINITIONS: list[dict] = [
    {
        "fold": 0,
        "train_start": "2005-01-01",
        "train_end": "2019-01-01",
        "val_start": "2019-01-01",
        "val_end": "2020-01-01",
        "test_start": "2020-01-01",
        "test_end": "2022-01-01",
    },
    {
        "fold": 1,
        "train_start": "2005-01-01",
        "train_end": "2021-01-01",
        "val_start": "2021-01-01",
        "val_end": "2022-01-01",
        "test_start": "2022-01-01",
        "test_end": "2024-01-01",
    },
    {
        "fold": 2,
        "train_start": "2005-01-01",
        "train_end": "2023-01-01",
        "val_start": "2023-01-01",
        "val_end": "2024-01-01",
        "test_start": "2024-01-01",
        "test_end": "2026-01-01",
    },
]

# Legacy fold for EXP 5
LEGACY_FOLD: dict = {
    "fold": 0,
    "train_start": "2014-01-01",
    "train_end": "2023-01-01",
    "val_start": "2023-01-01",
    "val_end": "2024-01-01",
    "test_start": "2024-01-01",
    "test_end": "2026-01-01",
}


# ---------------------------------------------------------------------------
# Stratified within-sector seen / holdout split
# ---------------------------------------------------------------------------

def create_seen_holdout_split(
    universe: dict,
    seed: int = 42,
    holdout_fraction: float = 0.20,
) -> dict:
    """Create a fixed stratified within-sector seen/holdout split for stocks only.

    ETF anchors (``universe.get('etf', [])`` and ``universe.get('etfs', [])``)
    are excluded from both seen and holdout splits.

    The split is stratified: within each sector approximately
    ``holdout_fraction`` of the stocks are assigned to holdout and the
    remainder to seen.  The assignment is deterministic for a given ``seed``.

    Args:
        universe: Universe dict from :func:`~data.universe.get_nasdaq100_universe`
            or :func:`~data.universe.get_sp500_universe`.
        seed: RNG seed for reproducible shuffling (default 42).
        holdout_fraction: Fraction of stocks to hold out per sector (default 0.20).

    Returns:
        dict with keys:
            - ``'seen'``: sorted list of seen stock tickers
            - ``'holdout'``: sorted list of holdout stock tickers
    """
    # Resolve ETF set
    etf_set: set[str] = set()
    etf_set.update(universe.get("etf", []))
    etf_set.update(universe.get("etfs", []))

    # All eligible stocks (not ETFs)
    all_stocks = [t for t in universe.get("stocks", []) if t not in etf_set]
    sector_map: dict[str, str] = universe.get("sector_map", {})

    # Group stocks by sector
    sector_buckets: dict[str, list[str]] = defaultdict(list)
    unassigned: list[str] = []
    for ticker in all_stocks:
        if ticker in sector_map:
            sector_buckets[sector_map[ticker]].append(ticker)
        else:
            unassigned.append(ticker)

    rng = np.random.default_rng(seed)

    seen_list: list[str] = []
    holdout_list: list[str] = []

    for sector in sorted(sector_buckets.keys()):
        bucket = sorted(sector_buckets[sector])  # sort for determinism
        rng.shuffle(bucket)
        n_holdout = max(1, math.floor(len(bucket) * holdout_fraction))
        holdout_list.extend(bucket[:n_holdout])
        seen_list.extend(bucket[n_holdout:])

    # Unassigned tickers go to seen
    seen_list.extend(sorted(unassigned))

    return {
        "seen": sorted(seen_list),
        "holdout": sorted(holdout_list),
    }


def get_sector_tickers(
    universe: dict,
    sector_name: str,
    split: dict,
    include_etfs: bool = True,
) -> dict[str, list[str]]:
    """Return seen and holdout tickers for a specific sector.

    Args:
        universe: Universe dict.
        sector_name: Sector label matching the universe's sector taxonomy.
        split: Output from :func:`create_seen_holdout_split`.
        include_etfs: If True, include ETF anchors in the sector's seen set.

    Returns:
        dict with keys ``'seen'`` and ``'holdout'`` for the sector.
    """
    sector_map: dict[str, str] = universe.get("sector_map", {})
    etf_sector_map: dict[str, str] = universe.get("etf_sector_map", {})

    seen_set = set(split["seen"])
    holdout_set = set(split["holdout"])

    seen_sector = [t for t in split["seen"] if sector_map.get(t) == sector_name]
    holdout_sector = [t for t in split["holdout"] if sector_map.get(t) == sector_name]

    if include_etfs:
        etf_tickers = [t for t, s in etf_sector_map.items() if s == sector_name]
        seen_sector = sorted(set(seen_sector) | set(etf_tickers))

    return {"seen": sorted(seen_sector), "holdout": sorted(holdout_sector)}


if __name__ == "__main__":
    from data.universe import get_nasdaq100_universe, get_sp500_universe

    ndx = get_nasdaq100_universe()
    split_ndx = create_seen_holdout_split(ndx)
    print(f"NASDAQ-100: {len(split_ndx['seen'])} seen, {len(split_ndx['holdout'])} holdout")

    sp5 = get_sp500_universe()
    split_sp5 = create_seen_holdout_split(sp5)
    print(f"S&P 500: {len(split_sp5['seen'])} seen, {len(split_sp5['holdout'])} holdout")
