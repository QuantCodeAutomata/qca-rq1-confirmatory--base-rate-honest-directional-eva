"""Visualization utilities for LoRA TimesFM experiment results.

All plotting functions write to ``output_path`` and intentionally do NOT
call ``plt.show()``, making them safe for headless/server environments.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
]


def _save_and_close(fig: plt.Figure, output_path: str) -> None:
    """Save figure to disk and release memory."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Directional accuracy plots
# ---------------------------------------------------------------------------


def plot_excess_accuracy_by_horizon(
    results_df: pd.DataFrame,
    universe: str,
    split: str,
    output_path: str,
) -> None:
    """Bar chart of excess accuracy (model minus always-up) by forecast horizon.

    Bars are grouped by cross-validation fold when multiple folds are present.
    A horizontal dashed line at y=0 marks the always-up baseline.

    Expected ``results_df`` columns: ``horizon``, ``fold``, ``excess_acc``.

    Args:
        results_df: Per-window or per-fold results DataFrame.
        universe: Stock universe label used in the title (e.g. 'S&P500').
        split: Data split label used in the title (e.g. 'test').
        output_path: Full path (incl. filename) where the figure is saved.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    horizons = sorted(results_df["horizon"].unique())
    folds = sorted(results_df["fold"].unique())
    n_folds = len(folds)
    bar_width = 0.8 / max(n_folds, 1)

    for fi, fold in enumerate(folds):
        fold_data = results_df[results_df["fold"] == fold]
        x_positions = [
            hi + (fi - n_folds / 2 + 0.5) * bar_width
            for hi, _ in enumerate(horizons)
        ]
        values = [
            fold_data.loc[fold_data["horizon"] == h, "excess_acc"].mean()
            for h in horizons
        ]
        ax.bar(
            x_positions,
            values,
            width=bar_width,
            color=_PALETTE[fi % len(_PALETTE)],
            label=f"Fold {fold}",
            alpha=0.85,
        )

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", label="Always-up baseline")
    ax.set_xticks(range(len(horizons)))
    ax.set_xticklabels([str(h) for h in horizons])
    ax.set_xlabel("Forecast Horizon (steps)")
    ax.set_ylabel("Excess Directional Accuracy")
    ax.set_title(f"Excess Accuracy vs Always-Up — {universe} ({split})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    _save_and_close(fig, output_path)


def plot_raw_vs_alwaysup(
    results_df: pd.DataFrame,
    universe: str,
    split: str,
    output_path: str,
) -> None:
    """Line chart of raw model accuracy and always-up accuracy by horizon.

    Averages over folds when multiple folds are present.

    Expected ``results_df`` columns: ``horizon``, ``fold``,
    ``acc_model``, ``acc_au``.

    Args:
        results_df: Per-fold directional accuracy results.
        universe: Stock universe label used in the title.
        split: Data split label used in the title.
        output_path: Full path where the figure is saved.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    summary = results_df.groupby("horizon")[["acc_model", "acc_au"]].mean().reset_index()
    horizons = summary["horizon"].values

    ax.plot(horizons, summary["acc_model"].values, marker="o", color=_PALETTE[0], label="LoRA Model")
    ax.plot(horizons, summary["acc_au"].values, marker="s", linestyle="--", color=_PALETTE[1], label="Always-Up")

    # Per-fold individual lines (light, for reference)
    for fold in results_df["fold"].unique():
        fd = results_df[results_df["fold"] == fold].sort_values("horizon")
        ax.plot(fd["horizon"], fd["acc_model"], color=_PALETTE[0], alpha=0.15, linewidth=0.8)

    ax.set_xlabel("Forecast Horizon (steps)")
    ax.set_ylabel("Directional Accuracy")
    ax.set_title(f"Model vs Always-Up Directional Accuracy — {universe} ({split})")
    ax.legend(loc="best")
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_ylim(0.0, 1.0)

    _save_and_close(fig, output_path)


def plot_balanced_acc_mcc(
    results_df: pd.DataFrame,
    universe: str,
    split: str,
    output_path: str,
) -> None:
    """Dual-axis line chart of balanced accuracy and MCC by forecast horizon.

    Left y-axis: balanced accuracy; right y-axis: MCC. Both are averaged
    over folds.

    Expected ``results_df`` columns: ``horizon``, ``fold``,
    ``balanced_acc``, ``mcc``.

    Args:
        results_df: Per-fold metric results.
        universe: Stock universe label used in the title.
        split: Data split label used in the title.
        output_path: Full path where the figure is saved.
    """
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    summary = results_df.groupby("horizon")[["balanced_acc", "mcc"]].mean().reset_index()
    horizons = summary["horizon"].values

    line1, = ax1.plot(
        horizons, summary["balanced_acc"].values,
        marker="o", color=_PALETTE[0], label="Balanced Accuracy",
    )
    line2, = ax2.plot(
        horizons, summary["mcc"].values,
        marker="^", color=_PALETTE[1], linestyle="--", label="MCC",
    )

    ax1.set_xlabel("Forecast Horizon (steps)")
    ax1.set_ylabel("Balanced Accuracy", color=_PALETTE[0])
    ax2.set_ylabel("MCC", color=_PALETTE[1])
    ax1.tick_params(axis="y", labelcolor=_PALETTE[0])
    ax2.tick_params(axis="y", labelcolor=_PALETTE[1])
    ax2.axhline(0.0, color="grey", linewidth=0.8, linestyle=":")

    lines = [line1, line2]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best")
    ax1.set_title(f"Balanced Accuracy & MCC by Horizon — {universe} ({split})")
    ax1.grid(linestyle=":", alpha=0.5)

    _save_and_close(fig, output_path)


def plot_bootstrap_intervals(
    results_df: pd.DataFrame,
    universe: str,
    split: str,
    output_path: str,
) -> None:
    """Error-bar plot of excess accuracy with bootstrap confidence intervals.

    Expected ``results_df`` columns: ``horizon``, ``excess_acc``,
    ``ci_lower``, ``ci_upper``.  One row per horizon (point estimates and
    CIs pre-computed via :func:`src.statistics.block_bootstrap_ci`).

    Args:
        results_df: Horizon-level excess accuracy with bootstrap CIs.
        universe: Stock universe label used in the title.
        split: Data split label used in the title.
        output_path: Full path where the figure is saved.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    df = results_df.sort_values("horizon")
    horizons = df["horizon"].values
    excess = df["excess_acc"].values
    lower = df["ci_lower"].values
    upper = df["ci_upper"].values

    yerr_lower = excess - lower
    yerr_upper = upper - excess

    ax.errorbar(
        horizons, excess,
        yerr=[yerr_lower, yerr_upper],
        fmt="o-", color=_PALETTE[0], ecolor=_PALETTE[2],
        elinewidth=1.5, capsize=4, label="Excess Accuracy ± CI",
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Always-Up baseline")

    ax.set_xlabel("Forecast Horizon (steps)")
    ax.set_ylabel("Excess Directional Accuracy")
    ax.set_title(f"Excess Accuracy with Bootstrap CIs — {universe} ({split})")
    ax.legend(loc="best")
    ax.grid(linestyle=":", alpha=0.5)

    _save_and_close(fig, output_path)


# ---------------------------------------------------------------------------
# Statistical test plots
# ---------------------------------------------------------------------------


def plot_dm_statistics(
    dm_df: pd.DataFrame,
    universe: str,
    output_path: str,
) -> None:
    """Grouped bar chart of Diebold-Mariano statistics by horizon and fold.

    Bars are coloured by fold; a horizontal dashed line at |DM|=1.96
    marks the approximate 5% significance threshold (two-tailed, normal).

    Expected ``dm_df`` columns: ``horizon``, ``fold``, ``dm_stat``.

    Args:
        dm_df: DM test results DataFrame.
        universe: Stock universe label used in the title.
        output_path: Full path where the figure is saved.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    horizons = sorted(dm_df["horizon"].unique())
    folds = sorted(dm_df["fold"].unique())
    n_folds = len(folds)
    bar_width = 0.8 / max(n_folds, 1)

    for fi, fold in enumerate(folds):
        fold_data = dm_df[dm_df["fold"] == fold]
        x_positions = [
            hi + (fi - n_folds / 2 + 0.5) * bar_width
            for hi, _ in enumerate(horizons)
        ]
        values = [
            fold_data.loc[fold_data["horizon"] == h, "dm_stat"].mean()
            for h in horizons
        ]
        ax.bar(
            x_positions,
            values,
            width=bar_width,
            color=_PALETTE[fi % len(_PALETTE)],
            alpha=0.85,
            label=f"Fold {fold}",
        )

    ax.axhline(1.96, color="red", linestyle="--", linewidth=1.0, label="±1.96 (α=0.05)")
    ax.axhline(-1.96, color="red", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xticks(range(len(horizons)))
    ax.set_xticklabels([str(h) for h in horizons])
    ax.set_xlabel("Forecast Horizon (steps)")
    ax.set_ylabel("DM Statistic")
    ax.set_title(f"Diebold-Mariano Statistics — {universe}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    _save_and_close(fig, output_path)


# ---------------------------------------------------------------------------
# Point-forecast comparison plot
# ---------------------------------------------------------------------------


def plot_point_error_comparison(
    results_df: pd.DataFrame,
    universe: str,
    output_path: str,
) -> None:
    """Bar chart comparing MAE of pooled LoRA vs zero-shot models.

    Expected ``results_df`` columns: ``method``, ``mae``.
    Typical ``method`` values: ``'LoRA'``, ``'Zero-Shot'``.

    Args:
        results_df: Method-level MAE results for the given universe.
        universe: Stock universe label used in the title.
        output_path: Full path where the figure is saved.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    methods = results_df["method"].tolist()
    mae_values = results_df["mae"].tolist()
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(methods))]

    bars = ax.bar(methods, mae_values, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6)

    for bar, val in zip(bars, mae_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(mae_values) * 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel("Model")
    ax.set_ylabel("MAE (z-score space)")
    ax.set_title(f"Point Forecast MAE Comparison — {universe}")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    _save_and_close(fig, output_path)


# ---------------------------------------------------------------------------
# Probabilistic calibration plot
# ---------------------------------------------------------------------------


def plot_calibration_curve(
    nominal_quantiles: np.ndarray,
    empirical_coverage: np.ndarray,
    output_path: str,
) -> None:
    """Plot nominal vs empirical coverage (calibration curve).

    A perfectly calibrated model lies on the diagonal y=x.  Points above
    the diagonal indicate over-coverage (conservative intervals); points
    below indicate under-coverage.

    Args:
        nominal_quantiles: Array of nominal coverage levels in [0, 1],
            e.g. [0.1, 0.2, …, 0.9].
        empirical_coverage: Array of empirical coverage fractions at each
            nominal level, same shape as ``nominal_quantiles``.
        output_path: Full path where the figure is saved.
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    nominal_quantiles = np.asarray(nominal_quantiles)
    empirical_coverage = np.asarray(empirical_coverage)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
    ax.plot(
        nominal_quantiles,
        empirical_coverage,
        marker="o",
        color=_PALETTE[0],
        label="Empirical coverage",
    )
    ax.fill_between(
        nominal_quantiles,
        nominal_quantiles,
        empirical_coverage,
        alpha=0.15,
        color=_PALETTE[0],
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal Coverage")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Prediction Interval Calibration")
    ax.legend(loc="upper left")
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_aspect("equal")

    _save_and_close(fig, output_path)


# ---------------------------------------------------------------------------
# Legacy comparison table-style plot
# ---------------------------------------------------------------------------


def plot_legacy_comparison(
    results_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Table-style plot comparing results across legacy experimental setups.

    Renders a matplotlib table from ``results_df``.  Numeric columns are
    formatted to 4 decimal places; all columns are displayed.

    Args:
        results_df: Comparison results DataFrame.  Any columns are accepted;
            typical columns include ``'setup'``, ``'universe'``, ``'horizon'``,
            ``'acc_model'``, ``'acc_au'``, ``'excess_acc'``, ``'mae'``.
        output_path: Full path where the figure is saved.
    """
    n_rows, n_cols = results_df.shape

    fig_width = max(8.0, n_cols * 1.6)
    fig_height = max(2.0, n_rows * 0.45 + 1.0)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    # Format cell values
    def _fmt(val):
        if isinstance(val, float):
            return f"{val:.4f}"
        return str(val)

    cell_text = [[_fmt(v) for v in row] for row in results_df.itertuples(index=False)]
    col_labels = list(results_df.columns)

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width(col=list(range(n_cols)))

    # Style header row
    for col_idx in range(n_cols):
        table[0, col_idx].set_facecolor("#4C72B0")
        table[0, col_idx].set_text_props(color="white", fontweight="bold")

    # Alternate row shading
    for row_idx in range(1, n_rows + 1):
        bg = "#F0F4F8" if row_idx % 2 == 0 else "white"
        for col_idx in range(n_cols):
            table[row_idx, col_idx].set_facecolor(bg)

    ax.set_title("Legacy Setup Comparison", fontsize=11, fontweight="bold", pad=10)

    _save_and_close(fig, output_path)
