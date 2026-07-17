"""EXP 4 — RQ4: Cross-universe robustness.

Applies the same LoRA evaluation protocol (as in EXP 1) to both NASDAQ-100
and S&P 500, then compares per-horizon results side-by-side.  Exploratory
p-values (McNemar, one per universe × horizon) are adjusted with the
Benjamini-Hochberg FDR procedure.

Outputs written to ``results_dir``:
  - ``exp4_raw.json``             — per-universe per-horizon metrics
  - ``exp4_run_meta.json``        — run metadata
  - ``exp4_side_by_side.png``     — side-by-side excess accuracy plot
  - ``exp4_fdr_pvalues.png``      — raw vs BH-adjusted p-values
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from data.loader import (
    build_windows,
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
from src.statistics import fdr_correction
from src.training import train_model

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_UNIVERSES = ["nasdaq100", "sp500"]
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
        model, tr_w, val_w,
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


def _run_universe(
    universe_name: str,
    artifact_dir: str,
    seed: int,
) -> dict:
    """Run the full EXP1 protocol for one universe and return aggregated metrics."""
    artifact = load_artifact(artifact_dir, universe_name)
    prices = artifact["prices"]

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

    fold_dfs: list = []

    # Fold format: (train_start, train_end, val_end, test_end)
    for fold_idx, (train_start, train_end, val_end, test_end) in enumerate(_FOLDS):
        # Normalization: train-only for training; train+val for test windows
        zscore_params_train = fit_normalization(
            prices, all_tickers, train_end, train_start_date=train_start
        )
        zscore_params_test = fit_normalization(
            prices, all_tickers, val_end, train_start_date=train_start
        )

        train_windows = build_windows(
            prices, seen_tickers, zscore_params_train,
            start_date=train_start, end_date=train_end,
            context_len=_CONTEXT_LEN, stride=21,
            max_windows_per_ticker=_MAX_TRAIN_WINDOWS,
        )
        model = _train_surrogate(train_windows, seed=seed + fold_idx)

        eval_windows = build_windows(
            prices, holdout_tickers, zscore_params_test,
            start_date=val_end, end_date=test_end,
            context_len=_CONTEXT_LEN, stride=21,
        )
        if not eval_windows:
            continue

        forecasts = generate_forecasts(model, eval_windows)

        for h in _HORIZONS:
            df_h = score_windows_for_horizon(
                eval_windows, forecasts, h, zscore_params_test
            )
            df_h["horizon"] = h
            df_h["fold"] = fold_idx
            fold_dfs.append(df_h)

    agg = aggregate_results_over_folds(fold_dfs, "holdout", _HORIZONS) if fold_dfs else {}
    return {
        "universe": universe_name,
        "agg": agg,
        "seen_tickers": seen_tickers,
        "holdout_tickers": holdout_tickers,
    }


def _save_side_by_side_plot(
    results_by_universe: dict,
    horizons: list,
    output_path: str,
) -> None:
    """Side-by-side excess accuracy line chart for all universes."""
    palette = ["#4C72B0", "#DD8452"]
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, (univ, res) in enumerate(results_by_universe.items()):
        agg = res["agg"]
        xs = []
        ys = []
        for h in horizons:
            if h in agg:
                xs.append(h)
                ys.append(agg[h]["excess_acc"])
        ax.plot(xs, ys, marker="o", color=palette[i % len(palette)], label=univ.upper())

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Always-Up baseline")
    ax.set_xlabel("Forecast Horizon (steps)")
    ax.set_ylabel("Excess Directional Accuracy")
    ax.set_title("Cross-Universe Robustness — Excess Accuracy by Horizon")
    ax.legend(loc="best")
    ax.grid(linestyle=":", alpha=0.5)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_fdr_plot(
    p_values_raw: list,
    p_values_adj: list,
    labels: list,
    output_path: str,
) -> None:
    """Plot raw vs BH-adjusted p-values with significance threshold lines."""
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.6), 5))

    ax.scatter(x, p_values_raw, color="#4C72B0", zorder=3, s=50, label="Raw p-value")
    ax.scatter(x, p_values_adj, color="#DD8452", marker="^", zorder=3, s=50,
               label="BH-adjusted p-value")
    ax.axhline(0.05, color="red", linestyle="--", linewidth=1.0, label="α = 0.05")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("p-value")
    ax.set_title("McNemar p-values: Raw vs BH-FDR Adjusted (EXP4)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_ylim(-0.02, 1.05)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_exp4_rq4(
    artifact_dir: str = "data/artifacts",
    results_dir: str = "results",
    seed: int = 42,
) -> dict:
    """Run EXP 4 — RQ4: cross-universe robustness.

    Args:
        artifact_dir: Directory containing universe artifact pickles.
        results_dir: Directory where outputs are written.
        seed: Global random seed.

    Returns:
        Dict with keys:
          - ``'nasdaq100'``: per-horizon aggregated metrics for NASDAQ-100
          - ``'sp500'``: per-horizon aggregated metrics for S&P 500
          - ``'fdr_result'``: BH-FDR correction output
    """
    exp = BaseExperiment(results_dir, seed)
    np.random.seed(seed)

    # ------------------------------------------------------------------ #
    # 1. Run the same evaluation protocol on both universes
    # ------------------------------------------------------------------ #
    results_by_universe: dict = {}
    for univ in _UNIVERSES:
        results_by_universe[univ] = _run_universe(univ, artifact_dir, seed)

    # ------------------------------------------------------------------ #
    # 2. Collect all McNemar p-values for BH-FDR correction
    # ------------------------------------------------------------------ #
    p_values_raw: list = []
    fdr_labels: list = []

    for univ in _UNIVERSES:
        agg = results_by_universe[univ]["agg"]
        for h in _HORIZONS:
            if h in agg:
                p = agg[h]["mcnemar"]["p_value"]
                p_values_raw.append(float(p) if not (p != p) else 1.0)  # nan→1
            else:
                p_values_raw.append(1.0)
            fdr_labels.append(f"{univ}_h{h}")

    fdr_result = fdr_correction(np.array(p_values_raw), alpha=0.05)
    p_values_adj = [float(v) for v in fdr_result["corrected_p"]]

    # ------------------------------------------------------------------ #
    # 3. Save plots
    # ------------------------------------------------------------------ #
    _save_side_by_side_plot(
        results_by_universe,
        _HORIZONS,
        output_path=os.path.join(results_dir, "exp4_side_by_side.png"),
    )

    _save_fdr_plot(
        p_values_raw,
        p_values_adj,
        fdr_labels,
        output_path=os.path.join(results_dir, "exp4_fdr_pvalues.png"),
    )

    # ------------------------------------------------------------------ #
    # 4. Save raw results
    # ------------------------------------------------------------------ #
    raw = {
        "universes": _UNIVERSES,
        "horizons": _HORIZONS,
        "results": {
            univ: {
                "agg": {str(h): m for h, m in res["agg"].items()},
                "seen_tickers": res["seen_tickers"],
                "holdout_tickers": res["holdout_tickers"],
            }
            for univ, res in results_by_universe.items()
        },
        "fdr": {
            "labels": fdr_labels,
            "p_values_raw": p_values_raw,
            "p_values_adjusted": p_values_adj,
            "rejected": [bool(v) for v in fdr_result["rejected"]],
            "alpha": float(fdr_result["alpha"]),
            "n_rejected": int(sum(fdr_result["rejected"])),
        },
    }
    exp.save_raw_json(raw, "exp4_raw.json")

    # ------------------------------------------------------------------ #
    # 5. Save run metadata
    # ------------------------------------------------------------------ #
    meta = exp.get_base_meta()
    meta.update(
        {
            "experiment": "EXP4_RQ4",
            "universes": _UNIVERSES,
            "n_folds": len(_FOLDS),
            "folds": [
                {"fold": i, "train_start": ts, "train_end": te, "val_end": ve, "test_end": xe}
                for i, (ts, te, ve, xe) in enumerate(_FOLDS)
            ],
            "fold_semantics": "half-open intervals (train_start, train_end, val_end, test_end); normalization fit train-only for val, train+val for test",
            "horizons": _HORIZONS,
            "n_fdr_tests": len(p_values_raw),
            "fdr_family_definition": "all horizon-wise excess-accuracy tests within each universe",
            "fdr_alpha": 0.05,
            "fdr_method": "Benjamini-Hochberg (fdr_bh)",
            "max_train_windows_per_ticker": _MAX_TRAIN_WINDOWS,
            "n_epochs": _N_EPOCHS,
            "context_len": _CONTEXT_LEN,
        }
    )
    exp.save_run_meta(meta, "exp4_run_meta.json")

    return {
        "nasdaq100": results_by_universe.get("nasdaq100", {}).get("agg", {}),
        "sp500": results_by_universe.get("sp500", {}).get("agg", {}),
        "fdr_result": {
            "labels": fdr_labels,
            "p_raw": p_values_raw,
            "p_adj": p_values_adj,
            "rejected": [bool(v) for v in fdr_result["rejected"]],
        },
    }
