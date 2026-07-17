"""EXP 1 — RQ1: Base-rate-honest directional evaluation.

Evaluates LoRA-fine-tuned SurrogateTimesFM against the always-up baseline
across seven forecast horizons using three expanding-window cross-validation
folds.  Both seen (in-sample ticker set) and holdout (out-of-sample ticker
set) stocks are evaluated independently.

Outputs written to ``results_dir``:
  - ``exp1_{universe_name}_raw.json``       — per-horizon aggregated metrics
  - ``exp1_{universe_name}_run_meta.json``  — run configuration and metadata
  - ``exp1_{universe_name}_excess_acc.png`` — excess accuracy bar chart
  - ``exp1_{universe_name}_acc_vs_au.png``  — raw accuracy vs always-up
  - ``exp1_{universe_name}_bootstrap_ci.png`` — bootstrap CI plot (holdout)
  - ``exp1_{universe_name}_balanced_mcc.png`` — balanced accuracy & MCC
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from data.loader import (
    build_windows,
    compute_naive_mae_per_ticker,
    fit_normalization,
    load_artifact,
    make_seen_holdout_split,
)
from exp.base_experiment import BaseExperiment
from exp.evaluation import (
    aggregate_results_over_folds,
    generate_forecasts,
    score_windows_for_horizon,
)
from src.model import SurrogateTimesFM
from src.training import train_model
from src.visualization import (
    plot_balanced_acc_mcc,
    plot_bootstrap_intervals,
    plot_excess_accuracy_by_horizon,
    plot_raw_vs_alwaysup,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_HORIZONS = [2, 4, 8, 16, 32, 64, 128]

# Expanding walk-forward folds — half-open date intervals per the paper.
# Format: (train_start, train_end, val_end, test_end)
# train=[train_start, train_end)  val=[train_end, val_end)  test=[val_end, test_end)
_FOLDS = [
    # Fold 0: train 2005-2019, val 2019-2020, test 2020-2022
    ("2005-01-01", "2019-01-01", "2020-01-01", "2022-01-01"),
    # Fold 1: train 2005-2021, val 2021-2022, test 2022-2024
    ("2005-01-01", "2021-01-01", "2022-01-01", "2024-01-01"),
    # Fold 2: train 2005-2023, val 2023-2024, test 2024-2026
    ("2005-01-01", "2023-01-01", "2024-01-01", "2026-01-01"),
]

# Quick-run limits (CPU-safe; full run would use None for caps)
_MAX_SEEN = 12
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
    """Initialise and LoRA-fine-tune a SurrogateTimesFM on *train_windows*."""
    model = SurrogateTimesFM()
    model.enable_lora_mode()

    if not train_windows:
        return model

    # Hold out last 20 % as validation to satisfy train_model's API
    n_val = max(1, len(train_windows) // 5)
    val_w = train_windows[-n_val:]
    tr_w = train_windows[:-n_val] or train_windows  # fallback if too few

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
        patience=n_epochs,       # effectively disabled for short runs
        grad_clip=1.0,
        seed=seed,
    )
    return model


def _build_results_df(fold_dfs: list, split: str) -> pd.DataFrame:
    """Concatenate per-fold, per-horizon DataFrames and add split column."""
    df = pd.concat(fold_dfs, ignore_index=True)
    df["split"] = split
    return df


def _fold_metrics_df(agg: dict, fold_idx: int) -> pd.DataFrame:
    """Convert aggregated metrics dict to a tidy DataFrame row per horizon."""
    rows = []
    for h, m in agg.items():
        rows.append(
            {
                "fold": fold_idx,
                "horizon": h,
                "acc_model": m["acc_model"],
                "acc_au": m["acc_au"],
                "excess_acc": m["excess_acc"],
                "balanced_acc": m["balanced_acc"],
                "mcc": m["mcc"],
                "mcnemar_p": m["mcnemar"]["p_value"],
                "ci_lower": m["bootstrap_ci"]["lower"],
                "ci_upper": m["bootstrap_ci"]["upper"],
                "n_windows": m["n_windows"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_exp1_rq1(
    universe_name: str,
    artifact_dir: str = "data/artifacts",
    results_dir: str = "results",
    seed: int = 42,
) -> dict:
    """Run EXP 1 — RQ1: base-rate-honest directional evaluation.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'``.
        artifact_dir: Directory containing the universe artifact pickle.
        results_dir: Directory where outputs are written.
        seed: Global random seed.

    Returns:
        Dict with keys ``'holdout'`` and ``'seen'``, each mapping to a
        per-horizon metrics dict (see :func:`~exp.evaluation.aggregate_results_over_folds`).
        Also includes ``'fold_metrics_df_holdout'`` and ``'fold_metrics_df_seen'``
        as tidy DataFrames.
    """
    exp = BaseExperiment(results_dir, seed)
    np.random.seed(seed)

    # ------------------------------------------------------------------ #
    # 1. Load artifact and verify checksum
    # ------------------------------------------------------------------ #
    artifact = load_artifact(artifact_dir, universe_name)
    prices = artifact["prices"]

    # ------------------------------------------------------------------ #
    # 2. Fixed sector-stratified seen / holdout split (seed 42, 80/20)
    # ETFs excluded from holdout pool per the paper's protocol.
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

    # ------------------------------------------------------------------ #
    # 3. Cross-validation folds
    # Fold format: (train_start, train_end, val_end, test_end)
    # Normalization: train-only for val windows, train+val for test windows.
    # ------------------------------------------------------------------ #
    fold_dfs_holdout: list = []
    fold_dfs_seen: list = []
    fold_metrics_holdout: list = []
    fold_metrics_seen: list = []
    fold_histories: list = []

    for fold_idx, (train_start, train_end, val_end, test_end) in enumerate(_FOLDS):
        # ---- 3a. Normalization for training (train-only scalar) ----
        zscore_params_train = fit_normalization(
            prices, all_tickers, train_end, train_start_date=train_start
        )
        # ---- normalization for test windows (train+val scalar) ----
        zscore_params_test = fit_normalization(
            prices, all_tickers, val_end, train_start_date=train_start
        )

        # ---- 3b. Training windows for seen stocks only ----
        train_windows = build_windows(
            prices,
            seen_tickers,
            zscore_params_train,
            start_date=train_start,
            end_date=train_end,
            context_len=_CONTEXT_LEN,
            stride=21,
            max_windows_per_ticker=_MAX_TRAIN_WINDOWS,
        )

        # ---- 3c. Fine-tune LoRA surrogate ----
        model = _train_surrogate(train_windows, seed=seed + fold_idx)
        fold_histories.append(
            {"fold": fold_idx, "n_train_windows": len(train_windows)}
        )

        # ---- 3d. Build evaluation (test) windows using test-period normalization ----
        eval_start = val_end    # test window starts after validation period
        eval_end = test_end
        zscore_params = zscore_params_test  # use train+val normalization for test

        eval_windows_holdout = build_windows(
            prices,
            holdout_tickers,
            zscore_params,
            start_date=eval_start,
            end_date=eval_end,
            context_len=_CONTEXT_LEN,
            stride=21,
        )
        eval_windows_seen = build_windows(
            prices,
            seen_tickers,
            zscore_params,
            start_date=eval_start,
            end_date=eval_end,
            context_len=_CONTEXT_LEN,
            stride=21,
        )

        # ---- 3e. Generate forecasts ----
        forecasts_holdout = generate_forecasts(model, eval_windows_holdout)
        forecasts_seen = generate_forecasts(model, eval_windows_seen)

        # ---- 3f. Score for each horizon ----
        horizon_dfs_holdout: list = []
        horizon_dfs_seen: list = []

        for h in _HORIZONS:
            df_h = score_windows_for_horizon(
                eval_windows_holdout, forecasts_holdout, h, zscore_params
            )
            df_h["horizon"] = h
            df_h["fold"] = fold_idx
            horizon_dfs_holdout.append(df_h)

            df_hs = score_windows_for_horizon(
                eval_windows_seen, forecasts_seen, h, zscore_params
            )
            df_hs["horizon"] = h
            df_hs["fold"] = fold_idx
            horizon_dfs_seen.append(df_hs)

        fold_df_holdout = pd.concat(horizon_dfs_holdout, ignore_index=True)
        fold_df_seen = pd.concat(horizon_dfs_seen, ignore_index=True)
        fold_dfs_holdout.append(fold_df_holdout)
        fold_dfs_seen.append(fold_df_seen)

        # Per-fold aggregate for diagnostic purposes
        agg_h = aggregate_results_over_folds(
            [fold_df_holdout], "holdout", _HORIZONS
        )
        agg_s = aggregate_results_over_folds(
            [fold_df_seen], "seen", _HORIZONS
        )
        fold_metrics_holdout.append(_fold_metrics_df(agg_h, fold_idx))
        fold_metrics_seen.append(_fold_metrics_df(agg_s, fold_idx))

    # ------------------------------------------------------------------ #
    # 4. Aggregate over all folds
    # ------------------------------------------------------------------ #
    agg_holdout = aggregate_results_over_folds(fold_dfs_holdout, "holdout", _HORIZONS)
    agg_seen = aggregate_results_over_folds(fold_dfs_seen, "seen", _HORIZONS)

    fm_df_holdout = pd.concat(fold_metrics_holdout, ignore_index=True)
    fm_df_seen = pd.concat(fold_metrics_seen, ignore_index=True)

    # ------------------------------------------------------------------ #
    # 5. Build bootstrap CI summary for plotting
    # ------------------------------------------------------------------ #
    ci_rows = []
    for h, m in agg_holdout.items():
        ci_rows.append(
            {
                "horizon": h,
                "excess_acc": m["excess_acc"],
                "ci_lower": m["bootstrap_ci"]["lower"],
                "ci_upper": m["bootstrap_ci"]["upper"],
            }
        )
    ci_df = pd.DataFrame(ci_rows).sort_values("horizon")

    # ------------------------------------------------------------------ #
    # 6. Save plots
    # ------------------------------------------------------------------ #
    tag = f"exp1_{universe_name}"

    plot_excess_accuracy_by_horizon(
        fm_df_holdout,
        universe=universe_name.upper(),
        split="holdout",
        output_path=os.path.join(results_dir, f"{tag}_excess_acc.png"),
    )
    plot_raw_vs_alwaysup(
        fm_df_holdout,
        universe=universe_name.upper(),
        split="holdout",
        output_path=os.path.join(results_dir, f"{tag}_acc_vs_au.png"),
    )
    if len(ci_df) > 0:
        plot_bootstrap_intervals(
            ci_df,
            universe=universe_name.upper(),
            split="holdout",
            output_path=os.path.join(results_dir, f"{tag}_bootstrap_ci.png"),
        )
    plot_balanced_acc_mcc(
        fm_df_holdout,
        universe=universe_name.upper(),
        split="holdout",
        output_path=os.path.join(results_dir, f"{tag}_balanced_mcc.png"),
    )

    # ------------------------------------------------------------------ #
    # 7. Save raw results
    # ------------------------------------------------------------------ #
    raw_results = {
        "universe": universe_name,
        "seen_tickers": seen_tickers,
        "holdout_tickers": holdout_tickers,
        "horizons": _HORIZONS,
        "folds": [
            {"train_start": f[0], "train_end": f[1],
             "val_end": f[2], "test_end": f[3]}
            for f in _FOLDS
        ],
        "agg_holdout": {str(h): v for h, v in agg_holdout.items()},
        "agg_seen": {str(h): v for h, v in agg_seen.items()},
        "fold_metrics_holdout": fm_df_holdout.to_dict(orient="records"),
        "fold_metrics_seen": fm_df_seen.to_dict(orient="records"),
        "fold_histories": fold_histories,
    }
    exp.save_raw_json(raw_results, f"{tag}_raw.json")

    # ------------------------------------------------------------------ #
    # 8. Save run metadata
    # ------------------------------------------------------------------ #
    meta = exp.get_base_meta()
    meta.update(
        {
            "experiment": "EXP1_RQ1",
            "universe": universe_name,
            "n_folds": len(_FOLDS),
            "horizons": _HORIZONS,
            "n_seen_tickers": len(seen_tickers),
            "n_holdout_tickers": len(holdout_tickers),
            "max_train_windows_per_ticker": _MAX_TRAIN_WINDOWS,
            "n_epochs": _N_EPOCHS,
            "context_len": _CONTEXT_LEN,
            "artifact_dir": artifact_dir,
            "results_dir": results_dir,
        }
    )
    exp.save_run_meta(meta, f"{tag}_run_meta.json")

    return {
        "holdout": agg_holdout,
        "seen": agg_seen,
        "fold_metrics_df_holdout": fm_df_holdout,
        "fold_metrics_df_seen": fm_df_seen,
    }
