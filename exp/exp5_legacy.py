"""EXP 5 — Legacy 2014+ Reassessment.

Re-runs the directional evaluation protocol with a **single fixed fold**
matching common legacy benchmarking setups:

  - Train : [2014-01-01, 2023-01-01)  (9 years)
  - Val   : [2023-01-01, 2024-01-01)  (1 year — informational, not for selection)
  - Test  : [2024-01-01, 2026-01-01)  (clipped to data end)

Reports horizons h ∈ {8, 32, 64, 128} and compares raw model accuracy,
always-up accuracy, and excess accuracy in a table-style plot.

Outputs written to ``results_dir``:
  - ``exp5_{universe_name}_raw.json``          — per-horizon metrics
  - ``exp5_{universe_name}_run_meta.json``      — run metadata
  - ``exp5_{universe_name}_legacy_table.png``  — table-style comparison plot
  - ``exp5_{universe_name}_legacy_acc.png``    — accuracy vs always-up line chart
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
from src.training import train_model
from src.visualization import plot_legacy_comparison, plot_raw_vs_alwaysup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_HORIZONS = [8, 32, 64, 128]

_TRAIN_START = "2014-01-01"
_TRAIN_END = "2023-01-01"    # exclusive
_VAL_START = "2023-01-01"
_VAL_END = "2024-01-01"
_TEST_START = "2024-01-01"
_TEST_END = "2026-01-01"     # clipped to available data

_MAX_SEEN = 10
_MAX_HOLDOUT = 5
_MAX_TRAIN_WINDOWS = 30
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


def _build_acc_df(agg: dict, split: str) -> pd.DataFrame:
    """Convert aggregated metrics dict to tidy DataFrame for plotting."""
    rows = []
    for h, m in agg.items():
        rows.append(
            {
                "fold": 0,
                "horizon": h,
                "acc_model": m["acc_model"],
                "acc_au": m["acc_au"],
                "excess_acc": m["excess_acc"],
                "balanced_acc": m["balanced_acc"],
                "mcc": m["mcc"],
                "split": split,
            }
        )
    return pd.DataFrame(rows)


def _build_legacy_table_df(agg_test: dict, agg_val: dict, horizons: list) -> pd.DataFrame:
    """Build a comparison DataFrame for the legacy table-style plot."""
    rows = []
    for h in horizons:
        for split, agg in [("test", agg_test), ("val", agg_val)]:
            if h not in agg:
                continue
            m = agg[h]
            rows.append(
                {
                    "split": split,
                    "horizon": h,
                    "acc_model": round(m["acc_model"], 4),
                    "acc_au": round(m["acc_au"], 4),
                    "excess_acc": round(m["excess_acc"], 4),
                    "mcnemar_p": round(m["mcnemar"]["p_value"], 4),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_exp5_legacy(
    universe_name: str = "nasdaq100",
    artifact_dir: str = "data/artifacts",
    results_dir: str = "results",
    seed: int = 42,
) -> dict:
    """Run EXP 5 — Legacy 2014+ reassessment with a single fixed fold.

    Args:
        universe_name: ``'nasdaq100'`` or ``'sp500'`` (default ``'nasdaq100'``).
        artifact_dir: Directory containing the universe artifact pickle.
        results_dir: Directory where outputs are written.
        seed: Global random seed.

    Returns:
        Dict with keys:
          - ``'test'``: per-horizon aggregated metrics on test split
          - ``'val'``: per-horizon aggregated metrics on validation split
          - ``'legacy_table'``: tidy DataFrame for table comparison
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
    # 3. Normalization:
    #    - training/validation windows: fit on train period only
    #    - test windows: fit on train + validation period (no leakage)
    # ------------------------------------------------------------------ #
    zscore_params = fit_normalization(
        prices, all_tickers, _TRAIN_END, train_start_date=_TRAIN_START
    )
    zscore_params_test = fit_normalization(
        prices, all_tickers, _VAL_END, train_start_date=_TRAIN_START
    )

    # ------------------------------------------------------------------ #
    # 4. Build training windows and fine-tune model
    # ------------------------------------------------------------------ #
    train_windows = build_windows(
        prices, seen_tickers, zscore_params,
        start_date=_TRAIN_START, end_date=_TRAIN_END,
        context_len=_CONTEXT_LEN, stride=21,
        max_windows_per_ticker=_MAX_TRAIN_WINDOWS,
    )
    model = _train_surrogate(train_windows, seed=seed)

    # ------------------------------------------------------------------ #
    # 5. Evaluate on validation split (informational / sanity check)
    # ------------------------------------------------------------------ #
    val_windows = build_windows(
        prices, holdout_tickers, zscore_params,
        start_date=_VAL_START, end_date=_VAL_END,
        context_len=_CONTEXT_LEN, stride=21,
    )
    forecasts_val = generate_forecasts(model, val_windows) if val_windows else {}

    val_fold_dfs: list = []
    for h in _HORIZONS:
        if not val_windows:
            break
        df_h = score_windows_for_horizon(val_windows, forecasts_val, h, zscore_params)
        df_h["horizon"] = h
        df_h["fold"] = 0
        val_fold_dfs.append(df_h)

    agg_val = aggregate_results_over_folds(val_fold_dfs, "val", _HORIZONS) if val_fold_dfs else {}

    # ------------------------------------------------------------------ #
    # 6. Evaluate on test split (primary)
    # ------------------------------------------------------------------ #
    # Clip test_end to the last available date
    data_end = str(prices.index[-1].date())
    test_end = min(_TEST_END, data_end) if data_end < _TEST_END else _TEST_END

    # Use train+val normalization for test windows to prevent leakage
    test_windows = build_windows(
        prices, holdout_tickers, zscore_params_test,
        start_date=_TEST_START, end_date=test_end,
        context_len=_CONTEXT_LEN, stride=21,
    )
    forecasts_test = generate_forecasts(model, test_windows) if test_windows else {}

    test_fold_dfs: list = []
    for h in _HORIZONS:
        if not test_windows:
            break
        df_h = score_windows_for_horizon(test_windows, forecasts_test, h, zscore_params_test)
        df_h["horizon"] = h
        df_h["fold"] = 0
        test_fold_dfs.append(df_h)

    agg_test = aggregate_results_over_folds(test_fold_dfs, "test", _HORIZONS) if test_fold_dfs else {}

    # ------------------------------------------------------------------ #
    # 7. Build legacy comparison table
    # ------------------------------------------------------------------ #
    legacy_df = _build_legacy_table_df(agg_test, agg_val, _HORIZONS)

    # ------------------------------------------------------------------ #
    # 8. Save plots
    # ------------------------------------------------------------------ #
    tag = f"exp5_{universe_name}"

    if len(legacy_df) > 0:
        plot_legacy_comparison(
            legacy_df,
            output_path=os.path.join(results_dir, f"{tag}_legacy_table.png"),
        )

    acc_df_test = _build_acc_df(agg_test, "test")
    if len(acc_df_test) > 0:
        plot_raw_vs_alwaysup(
            acc_df_test,
            universe=universe_name.upper(),
            split="test (legacy fold)",
            output_path=os.path.join(results_dir, f"{tag}_legacy_acc.png"),
        )

    # ------------------------------------------------------------------ #
    # 9. Save raw results
    # ------------------------------------------------------------------ #
    raw = {
        "universe": universe_name,
        "seen_tickers": seen_tickers,
        "holdout_tickers": holdout_tickers,
        "horizons": _HORIZONS,
        "fold": {
            "train_start": _TRAIN_START,
            "train_end": _TRAIN_END,
            "val_start": _VAL_START,
            "val_end": _VAL_END,
            "test_start": _TEST_START,
            "test_end": test_end,
        },
        "agg_test": {str(h): v for h, v in agg_test.items()},
        "agg_val": {str(h): v for h, v in agg_val.items()},
        "legacy_table": legacy_df.to_dict(orient="records"),
        "n_train_windows": len(train_windows),
        "n_val_windows": len(val_windows),
        "n_test_windows": len(test_windows),
    }
    exp.save_raw_json(raw, f"{tag}_raw.json")

    # ------------------------------------------------------------------ #
    # 10. Save run metadata
    # ------------------------------------------------------------------ #
    meta = exp.get_base_meta()
    meta.update(
        {
            "experiment": "EXP5_LEGACY",
            "universe": universe_name,
            "horizons": _HORIZONS,
            "n_seen_tickers": len(seen_tickers),
            "n_holdout_tickers": len(holdout_tickers),
            "max_train_windows_per_ticker": _MAX_TRAIN_WINDOWS,
            "n_epochs": _N_EPOCHS,
            "context_len": _CONTEXT_LEN,
            "train_period": f"[{_TRAIN_START}, {_TRAIN_END})",
            "val_period": f"[{_VAL_START}, {_VAL_END})",
            "test_period": f"[{_TEST_START}, {test_end})",
        }
    )
    exp.save_run_meta(meta, f"{tag}_run_meta.json")

    return {
        "test": agg_test,
        "val": agg_val,
        "legacy_table": legacy_df,
    }
