"""EXP 3 — RQ3: LoRA vs zero-shot TimesFM.

Compares a LoRA-fine-tuned SurrogateTimesFM to a zero-shot (untrained)
SurrogateTimesFM using both point-forecast and directional metrics across
three expanding-window folds.

The zero-shot model instance is created separately and is never passed to
any training routine; its parameter integrity is asserted before and after
evaluation.

Outputs written to ``results_dir``:
  - ``exp3_{universe_name}_raw.json``            — per-horizon metric comparisons
  - ``exp3_{universe_name}_run_meta.json``        — run metadata
  - ``exp3_{universe_name}_mae_comparison.png``  — MAE bar chart
  - ``exp3_{universe_name}_dir_accuracy.png``    — directional accuracy line plot
"""

import copy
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
    compute_point_errors,
    generate_forecasts,
    score_windows_for_horizon,
)
from src.metrics import mae, mase, rmse, smape
from src.model import SurrogateTimesFM
from src.training import train_model
from src.visualization import plot_point_error_comparison

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_HORIZONS = [2, 4, 8, 16, 32, 64, 128]

_FOLDS = [
    # (train_start, train_end, val_end, test_end)
    ("2005-01-01", "2019-01-01", "2020-01-01", "2022-01-01"),
    ("2005-01-01", "2021-01-01", "2022-01-01", "2024-01-01"),
    ("2005-01-01", "2023-01-01", "2024-01-01", "2026-01-01"),
]

_MAX_SEEN = 12
_MAX_HOLDOUT = 6
_MAX_TRAIN_WINDOWS = 40
_N_EPOCHS = 5
_BATCH_SIZE = 16
_CONTEXT_LEN = 64


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _train_lora(
    train_windows: list,
    seed: int,
    n_epochs: int = _N_EPOCHS,
    batch_size: int = _BATCH_SIZE,
) -> SurrogateTimesFM:
    """Initialise and fine-tune a LoRA-enabled SurrogateTimesFM."""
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


def _snapshot_lora_state(model: SurrogateTimesFM) -> dict:
    """Capture a deepcopy of LoRA parameter values for integrity checking."""
    if model.lora_enabled and model._lora_A is not None:
        return copy.deepcopy(
            {
                "lora_A": model._lora_A.state_dict(),
                "lora_B": model._lora_B.state_dict(),
            }
        )
    return {}


def _aggregate_point_metrics(
    lora_errs: pd.DataFrame,
    zs_errs: pd.DataFrame,
    naive_mae_val: float,
) -> dict:
    """Compute aggregate MAE, RMSE, sMAPE, MASE for both models."""
    out = {}
    for label, df in [("lora", lora_errs), ("zero_shot", zs_errs)]:
        if len(df) == 0:
            out[label] = {"mae": float("nan"), "rmse": float("nan"),
                          "smape": float("nan"), "mase": float("nan")}
            continue
        y_true = df["y_true"].values
        y_pred = df["y_pred"].values
        out[label] = {
            "mae": float(mae(y_true, y_pred)),
            "rmse": float(rmse(y_true, y_pred)),
            "smape": float(smape(y_true, y_pred)),
            "mase": float(mase(y_true, y_pred, max(naive_mae_val, 1e-8))),
        }
    return out


def _save_dir_accuracy_plot(
    lora_metrics: dict,
    zs_metrics: dict,
    horizons: list,
    universe: str,
    output_path: str,
) -> None:
    """Line chart comparing LoRA vs zero-shot directional accuracy by horizon."""
    lora_acc = [lora_metrics.get(h, {}).get("acc_model", float("nan")) for h in horizons]
    zs_acc = [zs_metrics.get(h, {}).get("acc_model", float("nan")) for h in horizons]
    au_acc = [lora_metrics.get(h, {}).get("acc_au", float("nan")) for h in horizons]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(horizons, lora_acc, marker="o", label="LoRA", color="#4C72B0")
    ax.plot(horizons, zs_acc, marker="s", linestyle="--", label="Zero-Shot", color="#DD8452")
    ax.plot(horizons, au_acc, marker="^", linestyle=":", label="Always-Up", color="#55A868")
    ax.set_xlabel("Forecast Horizon (steps)")
    ax.set_ylabel("Directional Accuracy")
    ax.set_title(f"LoRA vs Zero-Shot — {universe} (holdout)")
    ax.legend(loc="best")
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_ylim(0.0, 1.0)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_exp3_rq3(
    universe_name: str,
    artifact_dir: str = "data/artifacts",
    results_dir: str = "results",
    seed: int = 42,
) -> dict:
    """Run EXP 3 — RQ3: LoRA fine-tuning vs zero-shot.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'``.
        artifact_dir: Directory containing the universe artifact pickle.
        results_dir: Directory where outputs are written.
        seed: Global random seed.

    Returns:
        Dict with keys:
          - ``'lora_metrics'``: per-horizon directional metric dict (LoRA model)
          - ``'zs_metrics'``: per-horizon directional metric dict (zero-shot)
          - ``'point_metrics'``: per-horizon MAE/RMSE/sMAPE/MASE comparison
    """
    exp = BaseExperiment(results_dir, seed)
    np.random.seed(seed)

    # ------------------------------------------------------------------ #
    # 1. Load artifact
    # ------------------------------------------------------------------ #
    artifact = load_artifact(artifact_dir, universe_name)
    prices = artifact["prices"]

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

    # ------------------------------------------------------------------ #
    # 3. Create zero-shot model ONCE — before any fold, never retrained
    # ------------------------------------------------------------------ #
    zs_model = SurrogateTimesFM()       # no enable_lora_mode → zero-shot
    assert not zs_model.lora_enabled, (
        "Zero-shot model must not have LoRA enabled."
    )
    zs_initial_state = copy.deepcopy(zs_model.state_dict())

    # ------------------------------------------------------------------ #
    # 4. Cross-validation folds
    # Fold format: (train_start, train_end, val_end, test_end)
    # Normalization: train-only for training; train+val for test windows.
    # ------------------------------------------------------------------ #
    fold_dfs_lora: list = []
    fold_dfs_zs: list = []
    point_metric_rows: list = []

    for fold_idx, (train_start, train_end, val_end, test_end) in enumerate(_FOLDS):
        # ---- 4a. Normalization ----
        zscore_params_train = fit_normalization(
            prices, all_tickers, train_end, train_start_date=train_start
        )
        zscore_params_test = fit_normalization(
            prices, all_tickers, val_end, train_start_date=train_start
        )

        naive_mae_map = compute_naive_mae_per_ticker(
            prices, all_tickers, zscore_params_train, train_end,
            train_start_date=train_start,
        )
        overall_naive = float(np.mean(list(naive_mae_map.values()))) if naive_mae_map else 1.0

        # ---- 4b. Train LoRA model ----
        train_windows = build_windows(
            prices, seen_tickers, zscore_params_train,
            start_date=train_start, end_date=train_end,
            context_len=_CONTEXT_LEN, stride=21,
            max_windows_per_ticker=_MAX_TRAIN_WINDOWS,
        )
        lora_model = _train_lora(train_windows, seed=seed + fold_idx)

        # ---- 4c. Assert zero-shot model is unmodified ----
        assert not zs_model.lora_enabled, (
            "Zero-shot model was unexpectedly modified (LoRA enabled)."
        )
        zs_current_state = zs_model.state_dict()
        for key in zs_initial_state.get("lstm", {}):
            np.testing.assert_array_equal(
                zs_initial_state["lstm"][key].numpy(),
                zs_current_state["lstm"][key].numpy(),
                err_msg=f"Zero-shot LSTM parameter '{key}' changed unexpectedly.",
            )

        # ---- 4d. Build evaluation windows (test period, train+val normalization) ----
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

        # ---- 4e. Generate forecasts ----
        lora_forecasts = generate_forecasts(lora_model, eval_windows)
        zs_forecasts = generate_forecasts(zs_model, eval_windows)

        # ---- 4f. Directional scoring ----
        for h in _HORIZONS:
            df_lora = score_windows_for_horizon(
                eval_windows, lora_forecasts, h, zscore_params
            )
            df_lora["horizon"] = h
            df_lora["fold"] = fold_idx
            fold_dfs_lora.append(df_lora)

            df_zs = score_windows_for_horizon(
                eval_windows, zs_forecasts, h, zscore_params
            )
            df_zs["horizon"] = h
            df_zs["fold"] = fold_idx
            fold_dfs_zs.append(df_zs)

        # ---- 4g. Point forecast errors at each horizon ----
        for h in _HORIZONS:
            lora_errs = compute_point_errors(
                eval_windows, lora_forecasts, h, zscore_params, naive_mae_map
            )
            zs_errs = compute_point_errors(
                eval_windows, zs_forecasts, h, zscore_params, naive_mae_map
            )

            pm = _aggregate_point_metrics(lora_errs, zs_errs, overall_naive)
            point_metric_rows.append(
                {
                    "fold": fold_idx,
                    "horizon": h,
                    "lora_mae": pm["lora"]["mae"],
                    "lora_rmse": pm["lora"]["rmse"],
                    "lora_smape": pm["lora"]["smape"],
                    "lora_mase": pm["lora"]["mase"],
                    "zs_mae": pm["zero_shot"]["mae"],
                    "zs_rmse": pm["zero_shot"]["rmse"],
                    "zs_smape": pm["zero_shot"]["smape"],
                    "zs_mase": pm["zero_shot"]["mase"],
                }
            )

    # ------------------------------------------------------------------ #
    # 5. Aggregate directional metrics over folds
    # ------------------------------------------------------------------ #
    lora_metrics = aggregate_results_over_folds(
        fold_dfs_lora, "holdout", _HORIZONS
    ) if fold_dfs_lora else {}

    zs_metrics = aggregate_results_over_folds(
        fold_dfs_zs, "holdout", _HORIZONS
    ) if fold_dfs_zs else {}

    point_df = pd.DataFrame(point_metric_rows)

    # ------------------------------------------------------------------ #
    # 6. Save plots
    # ------------------------------------------------------------------ #
    tag = f"exp3_{universe_name}"

    # MAE comparison bar chart (averaged over folds and horizons)
    if len(point_df) > 0:
        avg_mae_lora = float(point_df["lora_mae"].mean())
        avg_mae_zs = float(point_df["zs_mae"].mean())
        mae_df = pd.DataFrame(
            {"method": ["LoRA", "Zero-Shot"], "mae": [avg_mae_lora, avg_mae_zs]}
        )
        plot_point_error_comparison(
            mae_df,
            universe=universe_name.upper(),
            output_path=os.path.join(results_dir, f"{tag}_mae_comparison.png"),
        )

    # Directional accuracy comparison
    _save_dir_accuracy_plot(
        lora_metrics,
        zs_metrics,
        _HORIZONS,
        universe=universe_name.upper(),
        output_path=os.path.join(results_dir, f"{tag}_dir_accuracy.png"),
    )

    # ------------------------------------------------------------------ #
    # 7. Save raw results
    # ------------------------------------------------------------------ #
    raw = {
        "universe": universe_name,
        "seen_tickers": seen_tickers,
        "holdout_tickers": holdout_tickers,
        "horizons": _HORIZONS,
        "lora_metrics": {str(h): v for h, v in lora_metrics.items()},
        "zs_metrics": {str(h): v for h, v in zs_metrics.items()},
        "point_metrics": point_df.to_dict(orient="records"),
    }
    exp.save_raw_json(raw, f"{tag}_raw.json")

    # ------------------------------------------------------------------ #
    # 8. Save run metadata
    # ------------------------------------------------------------------ #
    meta = exp.get_base_meta()
    meta.update(
        {
            "experiment": "EXP3_RQ3",
            "universe": universe_name,
            "n_folds": len(_FOLDS),
            "folds": [
                {"fold": i, "train_start": ts, "train_end": te, "val_end": ve, "test_end": xe}
                for i, (ts, te, ve, xe) in enumerate(_FOLDS)
            ],
            "fold_semantics": "half-open intervals (train_start, train_end, val_end, test_end); normalization fit train-only for training, train+val for test",
            "horizons": _HORIZONS,
            "n_seen_tickers": len(seen_tickers),
            "n_holdout_tickers": len(holdout_tickers),
            "max_train_windows_per_ticker": _MAX_TRAIN_WINDOWS,
            "n_epochs": _N_EPOCHS,
            "context_len": _CONTEXT_LEN,
            "zero_shot_has_lora": False,
            "calibration": "skipped_surrogate_point_forecast_only",
        }
    )
    exp.save_run_meta(meta, f"{tag}_run_meta.json")

    return {
        "lora_metrics": lora_metrics,
        "zs_metrics": zs_metrics,
        "point_metrics": point_df,
    }
