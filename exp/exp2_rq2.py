"""EXP 2 — RQ2: Per-sector vs pooled LoRA on held-out S&P 500.

Trains one *pooled* LoRA model on all seen S&P 500 stocks and 11 *sector*
LoRA models (one per GICS sector).  Evaluates held-out stocks with both
model types and applies the Diebold-Mariano test to compare point-forecast
accuracy.

Outputs written to ``results_dir``:
  - ``exp2_sp500_raw.json``      — fold-level DM statistics and metrics
  - ``exp2_sp500_run_meta.json`` — run metadata
  - ``exp2_sp500_dm_stats.png``  — DM statistic bar chart by horizon / fold
"""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from data.loader import (
    SECTORS,
    build_windows,
    compute_naive_mae_per_ticker,
    fit_normalization,
    load_artifact,
    make_seen_holdout_split,
)
from exp.base_experiment import BaseExperiment
from exp.evaluation import (
    aggregate_results_over_folds,
    compute_point_errors,
    generate_forecasts,
    score_windows_for_horizon,
)
from src.model import SurrogateTimesFM
from src.statistics import diebold_mariano_test
from src.training import train_model
from src.visualization import plot_dm_statistics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_UNIVERSE = "sp500"
_HORIZONS = [2, 4, 8, 16, 32, 64, 128]
_DM_PRIMARY_H = 128
_DM_EXPLORATORY_H = [8, 32]

_FOLDS = [
    # (train_start, train_end, val_end, test_end)
    ("2005-01-01", "2019-01-01", "2020-01-01", "2022-01-01"),
    ("2005-01-01", "2021-01-01", "2022-01-01", "2024-01-01"),
    ("2005-01-01", "2023-01-01", "2024-01-01", "2026-01-01"),
]

_MAX_SEEN = 12       # CPU-safe cap; full run uses None
_MAX_HOLDOUT = 6
_MAX_TRAIN_WINDOWS = 40
_N_EPOCHS = 5
_BATCH_SIZE = 16
_CONTEXT_LEN = 64


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _train_surrogate(
    train_windows: list,
    seed: int,
    n_epochs: int = _N_EPOCHS,
    batch_size: int = _BATCH_SIZE,
) -> SurrogateTimesFM:
    model = SurrogateTimesFM()
    model.enable_lora_mode()

    if not train_windows:
        return model

    n_val = max(1, len(train_windows) // 5)
    val_w = train_windows[-n_val:]
    tr_w = train_windows[:-n_val] or train_windows

    bs = min(batch_size, len(tr_w))
    train_model(
        model,
        tr_w,
        val_w,
        batch_size=bs,
        lr=1e-3,
        weight_decay=0.0,
        max_epochs=n_epochs,
        min_epochs=1,
        patience=n_epochs,
        grad_clip=1.0,
        seed=seed,
    )
    return model


def _dm_results_for_horizon(
    pooled_errors: pd.DataFrame,
    sector_errors: pd.DataFrame,
    h: int,
) -> dict:
    """Run DM test comparing pooled vs sector model squared errors at horizon h."""
    pooled_h = pooled_errors[pooled_errors["horizon"] == h].copy()
    sector_h = sector_errors[sector_errors["horizon"] == h].copy()

    # Align on (ticker, origin_date)
    merged = pooled_h.merge(
        sector_h[["ticker", "origin_date", "se"]],
        on=["ticker", "origin_date"],
        suffixes=("_pooled", "_sector"),
    )

    if len(merged) < 4:
        return {
            "horizon": h,
            "dm_stat": float("nan"),
            "p_value": float("nan"),
            "mean_diff": float("nan"),
            "n_pairs": len(merged),
        }

    loss_pooled = merged["se_pooled"].values
    loss_sector = merged["se_sector"].values

    dm = diebold_mariano_test(loss_pooled, loss_sector, h=h)
    return {
        "horizon": h,
        "dm_stat": dm["dm_stat"],
        "p_value": dm["p_value"],
        "mean_diff": dm["mean_diff"],
        "n_pairs": int(len(merged)),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_exp2_rq2(
    artifact_dir: str = "data/artifacts",
    results_dir: str = "results",
    seed: int = 42,
) -> dict:
    """Run EXP 2 — RQ2: per-sector vs pooled LoRA on held-out SP500.

    Args:
        artifact_dir: Directory containing the SP500 artifact pickle.
        results_dir: Directory where outputs are written.
        seed: Global random seed.

    Returns:
        Dict with keys:
          - ``'dm_results'``: list of per-fold DM test result dicts
          - ``'fold_dir_metrics'``: list of per-fold directional metric dicts
          - ``'dm_df'``: tidy DataFrame of DM statistics for plotting
    """
    exp = BaseExperiment(results_dir, seed)
    np.random.seed(seed)

    # ------------------------------------------------------------------ #
    # 1. Load SP500 artifact
    # ------------------------------------------------------------------ #
    artifact = load_artifact(artifact_dir, _UNIVERSE)
    prices = artifact["prices"]
    sectors_map = artifact["sectors"]   # {ticker: sector}

    # ------------------------------------------------------------------ #
    # 2. Fixed seen / holdout split
    # ------------------------------------------------------------------ #
    etf_set = set(artifact.get("etfs", []))
    stock_tickers = [t for t in artifact["tickers"] if t not in etf_set]
    seen_tickers, holdout_tickers = make_seen_holdout_split(
        stock_tickers,
        holdout_fraction=0.2,
        n_seen_cap=_MAX_SEEN,
        n_holdout_cap=_MAX_HOLDOUT,
        seed=seed,
        sectors=artifact.get("sectors"),
        etf_set=etf_set,
    )
    all_tickers = seen_tickers + holdout_tickers

    # Build sector → seen_tickers mapping
    sector_to_seen: dict = {s: [] for s in SECTORS}
    for t in seen_tickers:
        sec = sectors_map.get(t, SECTORS[0])
        sector_to_seen[sec].append(t)

    # ------------------------------------------------------------------ #
    # 3. Cross-validation folds
    # Fold format: (train_start, train_end, val_end, test_end)
    # Normalization: train-only for val; train+val for test.
    # ------------------------------------------------------------------ #
    dm_results: list = []
    fold_dir_metrics: list = []
    dm_rows: list = []

    for fold_idx, (train_start, train_end, val_end, test_end) in enumerate(_FOLDS):
        # ---- 3a. Normalization: train-only for training; train+val for test ----
        zscore_params_train = fit_normalization(
            prices, all_tickers, train_end, train_start_date=train_start
        )
        zscore_params_test = fit_normalization(
            prices, all_tickers, val_end, train_start_date=train_start
        )

        naive_mae = compute_naive_mae_per_ticker(
            prices, all_tickers, zscore_params_train, train_end,
            train_start_date=train_start,
        )

        # ---- 3b. Train pooled model ----
        pooled_train_windows = build_windows(
            prices, seen_tickers, zscore_params_train,
            start_date=train_start, end_date=train_end,
            context_len=_CONTEXT_LEN, stride=21,
            max_windows_per_ticker=_MAX_TRAIN_WINDOWS,
        )
        pooled_model = _train_surrogate(
            pooled_train_windows, seed=seed + fold_idx
        )

        # ---- 3c. Train 11 sector models ----
        sector_models: dict = {}
        for sector in SECTORS:
            s_tickers = sector_to_seen.get(sector, [])
            if not s_tickers:
                sector_models[sector] = pooled_model   # fallback to pooled
                continue
            s_train_windows = build_windows(
                prices, s_tickers, zscore_params_train,
                start_date=train_start, end_date=train_end,
                context_len=_CONTEXT_LEN, stride=21,
                max_windows_per_ticker=_MAX_TRAIN_WINDOWS,
            )
            sector_models[sector] = _train_surrogate(
                s_train_windows,
                seed=seed + fold_idx + SECTORS.index(sector) * 100,
            )

        # ---- 3d. Evaluation windows for holdout stocks (test period) ----
        eval_start = val_end
        eval_end = test_end
        zscore_params = zscore_params_test

        eval_windows = build_windows(
            prices, holdout_tickers, zscore_params,
            start_date=eval_start, end_date=eval_end,
            context_len=_CONTEXT_LEN, stride=21,
        )

        if not eval_windows:
            continue

        # ---- 3e. Pooled forecasts ----
        pooled_forecasts = generate_forecasts(pooled_model, eval_windows)

        # ---- 3f. Sector forecasts (each holdout ticker uses its sector model) ----
        sector_forecasts: dict = {}
        for w in eval_windows:
            key = (w["ticker"], str(w["origin_date"]))
            if key not in sector_forecasts:
                sec = sectors_map.get(w["ticker"], SECTORS[0])
                sec_model = sector_models.get(sec, pooled_model)
                sector_forecasts[key] = sec_model.forecast(w["context"], horizon=128)

        # ---- 3g. Point errors at each horizon ----
        pooled_err_dfs: list = []
        sector_err_dfs: list = []

        for h in _HORIZONS:
            pe_pooled = compute_point_errors(
                eval_windows, pooled_forecasts, h, zscore_params, naive_mae
            )
            pe_pooled["horizon"] = h
            pooled_err_dfs.append(pe_pooled)

            pe_sector = compute_point_errors(
                eval_windows, sector_forecasts, h, zscore_params, naive_mae
            )
            pe_sector["horizon"] = h
            sector_err_dfs.append(pe_sector)

        pooled_errors_all = pd.concat(pooled_err_dfs, ignore_index=True)
        sector_errors_all = pd.concat(sector_err_dfs, ignore_index=True)

        # ---- 3h. DM test at primary and exploratory horizons ----
        dm_horizons = [_DM_PRIMARY_H] + _DM_EXPLORATORY_H
        fold_dm: list = []
        for h in dm_horizons:
            dm_res = _dm_results_for_horizon(pooled_errors_all, sector_errors_all, h)
            dm_res["fold"] = fold_idx
            dm_res["type"] = "primary" if h == _DM_PRIMARY_H else "exploratory"
            fold_dm.append(dm_res)
            dm_rows.append(dm_res)

        dm_results.append({"fold": fold_idx, "dm": fold_dm})

        # ---- 3i. Directional metrics (pooled model) ----
        fold_dir_dfs: list = []
        for h in _HORIZONS:
            df_h = score_windows_for_horizon(
                eval_windows, pooled_forecasts, h, zscore_params
            )
            df_h["horizon"] = h
            df_h["fold"] = fold_idx
            fold_dir_dfs.append(df_h)

        fold_dir_df = pd.concat(fold_dir_dfs, ignore_index=True)
        agg = aggregate_results_over_folds([fold_dir_df], "holdout", _HORIZONS)
        fold_dir_metrics.append(
            {
                "fold": fold_idx,
                "metrics": {str(h): m for h, m in agg.items()},
            }
        )

    # ------------------------------------------------------------------ #
    # 4. Build DM tidy DataFrame and plot
    # ------------------------------------------------------------------ #
    dm_df = pd.DataFrame(dm_rows)

    if len(dm_df) > 0 and {"horizon", "fold", "dm_stat"}.issubset(dm_df.columns):
        plot_dm_statistics(
            dm_df,
            universe=_UNIVERSE.upper(),
            output_path=os.path.join(results_dir, "exp2_sp500_dm_stats.png"),
        )

    # ------------------------------------------------------------------ #
    # 5. Save raw results
    # ------------------------------------------------------------------ #
    raw = {
        "universe": _UNIVERSE,
        "seen_tickers": seen_tickers,
        "holdout_tickers": holdout_tickers,
        "folds": [
            {"train_start": f[0], "train_end": f[1],
             "val_end": f[2], "test_end": f[3]}
            for f in _FOLDS
        ],
        "dm_results": dm_results,
        "fold_dir_metrics": fold_dir_metrics,
        "dm_summary": dm_df.to_dict(orient="records") if len(dm_df) > 0 else [],
    }
    exp.save_raw_json(raw, "exp2_sp500_raw.json")

    # ------------------------------------------------------------------ #
    # 6. Save run metadata
    # ------------------------------------------------------------------ #
    meta = exp.get_base_meta()
    meta.update(
        {
            "experiment": "EXP2_RQ2",
            "universe": _UNIVERSE,
            "n_sectors": len(SECTORS),
            "dm_primary_horizon": _DM_PRIMARY_H,
            "dm_exploratory_horizons": _DM_EXPLORATORY_H,
            "n_folds": len(_FOLDS),
            "n_seen_tickers": len(seen_tickers),
            "n_holdout_tickers": len(holdout_tickers),
            "max_train_windows_per_ticker": _MAX_TRAIN_WINDOWS,
            "n_epochs": _N_EPOCHS,
            "context_len": _CONTEXT_LEN,
        }
    )
    exp.save_run_meta(meta, "exp2_sp500_run_meta.json")

    return {
        "dm_results": dm_results,
        "fold_dir_metrics": fold_dir_metrics,
        "dm_df": dm_df,
    }
